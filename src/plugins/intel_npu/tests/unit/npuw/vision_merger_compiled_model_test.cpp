// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pipelines/vision_merger/vision_merger_compiled_model.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "compiled_model.hpp"
#include "intel_npu/config/npuw.hpp"
#include "intel_npu/npuw_private_properties.hpp"
#include "llm_test_helpers.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"

namespace {

using ov::test::npuw::MockSubCompiledModel;
using ov::test::npuw::NullPlugin;

constexpr std::size_t kMaxLen = 8;
constexpr std::size_t kHidden = 4;
// "merged" keeps one row out of every kMergeRatio input rows, like the Qwen-VL patch merger.
constexpr std::size_t kMergeRatio = 4;

// hidden_states [N, 4] and a mask [1, N, N] in; "copy" [N, 4], "merged" [N / 4, 4] and "attn" [N, 4] out.
// The mask reaches the attn_mask input of a ScaledDotProductAttention through Convert and Unsqueeze.
// N is dynamic for the public model and kMaxLen for the model wrapped by the merger.
std::shared_ptr<ov::Model> make_model(bool dynamic,
                                      const std::unordered_set<std::string>& mask_names = {"attention_mask"},
                                      const ov::element::Type& mask_type = ov::element::f32) {
    const ov::Dimension len = dynamic ? ov::Dimension::dynamic() : ov::Dimension(kMaxLen);
    auto hidden = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{len, kHidden});
    hidden->output(0).set_names({"hidden_states"});
    auto mask = std::make_shared<ov::op::v0::Parameter>(mask_type, ov::PartialShape{1, len, len});
    mask->output(0).set_names(mask_names);

    auto copy = std::make_shared<ov::op::v0::Relu>(hidden);
    copy->output(0).set_names({"copy"});
    auto start = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto stop = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {std::numeric_limits<int64_t>::max()});
    auto step = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {static_cast<int64_t>(kMergeRatio)});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto merged = std::make_shared<ov::op::v8::Slice>(hidden, start, stop, step, axis);
    merged->output(0).set_names({"merged"});

    auto qkv =
        std::make_shared<ov::op::v0::Unsqueeze>(hidden, ov::op::v0::Constant::create(ov::element::i64, {2}, {0, 1}));
    ov::Output<ov::Node> mask_f32 = mask;
    if (mask_type != ov::element::f32) {
        mask_f32 = std::make_shared<ov::op::v0::Convert>(mask, ov::element::f32);
    }
    auto mask_4d =
        std::make_shared<ov::op::v0::Unsqueeze>(mask_f32, ov::op::v0::Constant::create(ov::element::i64, {1}, {1}));
    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(qkv, qkv, qkv, mask_4d, false);
    auto attn =
        std::make_shared<ov::op::v0::Squeeze>(sdpa, ov::op::v0::Constant::create(ov::element::i64, {2}, {0, 1}));
    attn->output(0).set_names({"attn"});

    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(copy),
                                                        std::make_shared<ov::op::v0::Result>(merged),
                                                        std::make_shared<ov::op::v0::Result>(attn)},
                                       ov::ParameterVector{hidden, mask},
                                       "vision_merger_test_model");
}

// What the inner (static) model received on its last inference.
struct Seen {
    std::vector<float> hidden;
    std::vector<float> mask;
};

// Copies hidden_states to "copy" and every kMergeRatio-th row of it to "merged".
class ScriptedRequest final : public ov::ISyncInferRequest {
public:
    ScriptedRequest(const std::shared_ptr<const ov::ICompiledModel>& compiled_model, std::shared_ptr<Seen> seen)
        : ov::ISyncInferRequest(compiled_model),
          m_seen(std::move(seen)) {
        for (const auto& ports : {get_inputs(), get_outputs()}) {
            for (const auto& port : ports) {
                ov::ISyncInferRequest::set_tensor(
                    port,
                    ov::get_tensor_impl(ov::Tensor(port.get_element_type(), port.get_shape())));
            }
        }
    }

    void infer() override {
        const auto hidden = get_tensor(get_inputs()[0]);
        const auto mask = get_tensor(get_inputs()[1]);
        const auto* hidden_data = static_cast<const float*>(hidden->data());
        m_seen->hidden.assign(hidden_data, hidden_data + ov::shape_size(hidden->get_shape()));
        m_seen->mask.clear();
        for (std::size_t i = 0; i < ov::shape_size(mask->get_shape()); ++i) {
            m_seen->mask.push_back(mask->get_element_type() == ov::element::f16
                                       ? static_cast<float>(static_cast<const ov::float16*>(mask->data())[i])
                                       : static_cast<const float*>(mask->data())[i]);
        }

        std::memcpy(get_tensor(get_outputs()[0])->data(), hidden_data, hidden->get_byte_size());
        auto* merged = static_cast<float*>(get_tensor(get_outputs()[1])->data());
        for (std::size_t row = 0; row < kMaxLen / kMergeRatio; ++row) {
            std::memcpy(merged + row * kHidden, hidden_data + row * kMergeRatio * kHidden, kHidden * sizeof(float));
        }
    }

    void check_tensors() const override {}
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override {
        return {};
    }
    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        return {};
    }

private:
    std::shared_ptr<Seen> m_seen;
};

class ScriptedInner final : public MockSubCompiledModel {
public:
    ScriptedInner(const std::shared_ptr<ov::Model>& model,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  std::shared_ptr<Seen> seen)
        : MockSubCompiledModel(model, plugin, {}),
          m_seen(std::move(seen)) {}

    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        return std::make_shared<ScriptedRequest>(shared_from_this(), m_seen);
    }
    std::shared_ptr<ov::IAsyncInferRequest> create_infer_request() const override {
        return wrap_async_infer_request({});
    }

private:
    std::shared_ptr<Seen> m_seen;
};

class VisionMergerTest : public ::testing::Test {
protected:
    void SetUp() override {
        build();
    }

    void build(const std::unordered_set<std::string>& mask_names = {"attention_mask"},
               const ov::element::Type& mask_type = ov::element::f32) {
        m_plugin = std::make_shared<NullPlugin>();
        m_seen = std::make_shared<Seen>();
        auto inner = std::make_shared<ScriptedInner>(make_model(false, mask_names, mask_type), m_plugin, m_seen);
        m_compiled = std::make_shared<ov::npuw::VisionMergerCompiledModel>(make_model(true, mask_names, mask_type),
                                                                           inner,
                                                                           m_plugin,
                                                                           kMaxLen);
        m_mask_type = mask_type;
        m_request = m_compiled->create_sync_infer_request();
    }

    // hidden_states holds 1, 2, 3, ...; every attention_mask element is `mask_value`.
    void set_inputs(std::size_t hidden_len, std::size_t mask_len, float mask_value) {
        ov::Tensor hidden(ov::element::f32, ov::Shape{hidden_len, kHidden});
        std::iota(hidden.data<float>(), hidden.data<float>() + hidden.get_size(), 1.0f);
        ov::Tensor mask(m_mask_type, ov::Shape{1, mask_len, mask_len});
        if (m_mask_type == ov::element::f16) {
            std::fill_n(mask.data<ov::float16>(), mask.get_size(), ov::float16(mask_value));
        } else {
            std::fill_n(mask.data<float>(), mask.get_size(), mask_value);
        }
        m_request->set_tensor(m_compiled->inputs()[0], ov::get_tensor_impl(hidden));
        m_request->set_tensor(m_compiled->inputs()[1], ov::get_tensor_impl(mask));
    }

    std::shared_ptr<NullPlugin> m_plugin;
    std::shared_ptr<Seen> m_seen;
    std::shared_ptr<ov::npuw::VisionMergerCompiledModel> m_compiled;
    std::shared_ptr<ov::ISyncInferRequest> m_request;
    ov::element::Type m_mask_type = ov::element::f32;

    // The padded hidden rows and query rows are zero, the valid query rows see -inf on the padded keys.
    void expect_padded_inputs(std::size_t len, float mask_value) const {
        ASSERT_EQ(m_seen->hidden.size(), kMaxLen * kHidden);
        for (std::size_t i = 0; i < m_seen->hidden.size(); ++i) {
            EXPECT_EQ(m_seen->hidden[i], i < len * kHidden ? static_cast<float>(i + 1) : 0.0f)
                << "hidden_states[" << i << "]";
        }

        ASSERT_EQ(m_seen->mask.size(), kMaxLen * kMaxLen);
        for (std::size_t row = 0; row < kMaxLen; ++row) {
            for (std::size_t col = 0; col < kMaxLen; ++col) {
                const float value = m_seen->mask[row * kMaxLen + col];
                if (row >= len) {
                    EXPECT_EQ(value, 0.0f) << "padded query row " << row << ", col " << col;
                } else if (col >= len) {
                    EXPECT_TRUE(std::isinf(value) && value < 0.0f)
                        << "valid query row " << row << ", padded key " << col;
                } else {
                    EXPECT_EQ(value, mask_value) << "valid query row " << row << ", valid key " << col;
                }
            }
        }
    }

    // Every valid query row must see -inf on the padded keys and the unchanged value on the valid ones.
    void expect_padded_keys_hidden(std::size_t len, float mask_value) const {
        ASSERT_EQ(m_seen->mask.size(), kMaxLen * kMaxLen);
        for (std::size_t row = 0; row < len; ++row) {
            for (std::size_t col = 0; col < kMaxLen; ++col) {
                const float value = m_seen->mask[row * kMaxLen + col];
                if (col >= len) {
                    EXPECT_TRUE(std::isinf(value) && value < 0.0f) << "row " << row << ", padded key " << col;
                } else {
                    EXPECT_EQ(value, mask_value) << "row " << row << ", valid key " << col;
                }
            }
        }
    }
};

TEST_F(VisionMergerTest, PublicPortsStayDynamic) {
    EXPECT_EQ(m_compiled->inputs()[0].get_partial_shape(), (ov::PartialShape{-1, kHidden}));
    EXPECT_EQ(m_compiled->inputs()[1].get_partial_shape(), (ov::PartialShape{1, -1, -1}));
    EXPECT_EQ(m_compiled->dynamic_input_dims()[0], (std::vector<std::size_t>{0}));
    EXPECT_EQ(m_compiled->dynamic_input_dims()[1], (std::vector<std::size_t>{1, 2}));
    // Callers read the static dimensions off the tensor of a dynamic port before filling it.
    EXPECT_EQ(m_request->get_tensor(m_compiled->inputs()[0])->get_shape(), (ov::Shape{0, kHidden}));
}

TEST_F(VisionMergerTest, ReportsItsOptions) {
    EXPECT_TRUE(m_compiled->get_property(ov::intel_npu::npuw::vision_merger::enabled.name()).as<bool>());
    EXPECT_EQ(m_compiled->get_property(ov::intel_npu::npuw::vision_merger::max_len.name()).as<uint64_t>(), kMaxLen);
}

TEST_F(VisionMergerTest, PadsInputsAndHidesPaddedKeys) {
    constexpr std::size_t len = 4;
    set_inputs(len, len, 0.5f);
    m_request->infer();
    expect_padded_inputs(len, 0.5f);
}

TEST_F(VisionMergerTest, ClearsTheRowsLeftByALongerPreviousInput) {
    set_inputs(kMaxLen, kMaxLen, 0.5f);
    m_request->infer();

    constexpr std::size_t len = 4;
    set_inputs(len, len, 0.5f);
    m_request->infer();
    expect_padded_inputs(len, 0.5f);
}

TEST_F(VisionMergerTest, ReturnsOnlyTheValidRowsOfTheOutputs) {
    constexpr std::size_t len = 4;
    set_inputs(len, len, 0.0f);
    m_request->infer();

    const auto copy = m_request->get_tensor(m_compiled->outputs()[0]);
    ASSERT_EQ(copy->get_shape(), (ov::Shape{len, kHidden}));
    const auto* copy_data = static_cast<const float*>(copy->data());
    for (std::size_t i = 0; i < len * kHidden; ++i) {
        EXPECT_EQ(copy_data[i], static_cast<float>(i + 1)) << "copy[" << i << "]";
    }

    const auto merged = m_request->get_tensor(m_compiled->outputs()[1]);
    ASSERT_EQ(merged->get_shape(), (ov::Shape{len / kMergeRatio, kHidden}));
    const auto* merged_data = static_cast<const float*>(merged->data());
    for (std::size_t i = 0; i < kHidden; ++i) {
        EXPECT_EQ(merged_data[i], static_cast<float>(i + 1)) << "merged[" << i << "]";
    }
}

TEST_F(VisionMergerTest, FullLengthNeedsNoPadding) {
    set_inputs(kMaxLen, kMaxLen, 0.5f);
    m_request->infer();

    for (const float value : m_seen->mask) {
        EXPECT_EQ(value, 0.5f);
    }
    EXPECT_EQ(m_request->get_tensor(m_compiled->outputs()[1])->get_shape(),
              (ov::Shape{kMaxLen / kMergeRatio, kHidden}));
}

TEST_F(VisionMergerTest, ThrowsWhenDynamicDimensionsDisagree) {
    set_inputs(4, 3, 0.0f);
    OV_EXPECT_THROW_HAS_SUBSTRING(m_request->infer(), ov::Exception, "dynamic dimensions of the inputs disagree");
}

TEST_F(VisionMergerTest, ThrowsWhenInputExceedsMaxLen) {
    set_inputs(kMaxLen + 1, kMaxLen + 1, 0.0f);
    OV_EXPECT_THROW_HAS_SUBSTRING(m_request->infer(), ov::Exception, "do not fit NPUW_VISION_MERGER_MAX_LEN=8");
}

TEST_F(VisionMergerTest, ThrowsWhenOutputRowsAreFractional) {
    // 2 of 8 tokens would leave half a row of "merged".
    set_inputs(2, 2, 0.0f);
    OV_EXPECT_THROW_HAS_SUBSTRING(m_request->infer(), ov::Exception, "do not map to a whole number of rows");
}

TEST(VisionMergerCtorTest, ThrowsOnZeroMaxLen) {
    const auto plugin = std::make_shared<NullPlugin>();
    const ov::AnyMap properties{{ov::intel_npu::npuw::vision_merger::max_len.name(), std::size_t{0}}};
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::VisionMergerCompiledModel(make_model(true), plugin, properties),
                                  ov::Exception,
                                  "NPUW_VISION_MERGER_MAX_LEN must be greater than 0");
}

TEST(VisionMergerCtorTest, ThrowsOnModelWithoutDynamicInputs) {
    const auto plugin = std::make_shared<NullPlugin>();
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::VisionMergerCompiledModel(make_model(false), plugin, {}),
                                  ov::Exception,
                                  "no dynamic input dimension");
}

TEST(VisionMergerCtorTest, ThrowsWhenTheSdpaMaskHasAnUnsupportedLayout) {
    auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, kHidden});
    auto mask = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, -1});
    mask->output(0).set_names({"mask4d"});
    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, q, q, mask, false);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(sdpa)},
                                             ov::ParameterVector{q, mask});
    const auto plugin = std::make_shared<NullPlugin>();
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::VisionMergerCompiledModel(model, plugin, {}),
                                  ov::Exception,
                                  "only a [1, N, N] mask can have its padded keys hidden");
}

TEST(VisionMergerOptionsTest, TheSelectorAndTheLengthAreCacheKeys) {
    std::set<std::string> keys;
    ::intel_npu::for_each_cached_npuw_option([&](auto tag) {
        using Opt = typename decltype(tag)::type;
        keys.insert(std::string{Opt::key()});
    });
    EXPECT_TRUE(keys.count(ov::intel_npu::npuw::vision_merger::enabled.name()));
    EXPECT_TRUE(keys.count(ov::intel_npu::npuw::vision_merger::max_len.name()));
}

}  // namespace

TEST_F(VisionMergerTest, HidesPaddedKeysWhenTheMaskHasSeveralNames) {
    // get_any_name() would pick "0" here.
    build({"0", "attention_mask"});
    set_inputs(4, 4, 0.5f);
    m_request->infer();
    expect_padded_keys_hidden(4, 0.5f);
}

TEST_F(VisionMergerTest, HidesPaddedKeysOfAnF16Mask) {
    build({"attention_mask"}, ov::element::f16);
    set_inputs(4, 4, 0.5f);
    m_request->infer();
    expect_padded_keys_hidden(4, 0.5f);
}

TEST_F(VisionMergerTest, RejectsAnUnsupportedMaskType) {
    build();
    auto inner =
        std::make_shared<ScriptedInner>(make_model(false, {"attention_mask"}, ov::element::bf16), m_plugin, m_seen);
    auto compiled =
        std::make_shared<ov::npuw::VisionMergerCompiledModel>(make_model(true, {"attention_mask"}, ov::element::bf16),
                                                              inner,
                                                              m_plugin,
                                                              kMaxLen);
    OV_EXPECT_THROW_HAS_SUBSTRING(compiled->create_sync_infer_request(),
                                  ov::Exception,
                                  "only f32 and f16 are supported");
}

TEST_F(VisionMergerTest, ThrowsWhenAStaticDimensionDoesNotMatch) {
    // hidden_states is [?, 4]: a [4, 2] tensor must not be zero-padded to width 4.
    ov::Tensor hidden(ov::element::f32, ov::Shape{4, 2});
    ov::Tensor mask(ov::element::f32, ov::Shape{1, 4, 4});
    m_request->set_tensor(m_compiled->inputs()[0], ov::get_tensor_impl(hidden));
    m_request->set_tensor(m_compiled->inputs()[1], ov::get_tensor_impl(mask));
    OV_EXPECT_THROW_HAS_SUBSTRING(m_request->infer(), ov::Exception, "does not match the port shape");
}

TEST_F(VisionMergerTest, KeepsEveryElementOfAPartialMaskInPlace) {
    constexpr std::size_t len = 4;
    ov::Tensor hidden(ov::element::f32, ov::Shape{len, kHidden});
    std::iota(hidden.data<float>(), hidden.data<float>() + hidden.get_size(), 1.0f);
    ov::Tensor mask(ov::element::f32, ov::Shape{1, len, len});
    for (std::size_t row = 0; row < len; ++row) {
        for (std::size_t col = 0; col < len; ++col) {
            mask.data<float>()[row * len + col] = static_cast<float>(row * 100 + col);
        }
    }
    m_request->set_tensor(m_compiled->inputs()[0], ov::get_tensor_impl(hidden));
    m_request->set_tensor(m_compiled->inputs()[1], ov::get_tensor_impl(mask));
    m_request->infer();

    ASSERT_EQ(m_seen->mask.size(), kMaxLen * kMaxLen);
    for (std::size_t row = 0; row < len; ++row) {
        for (std::size_t col = 0; col < len; ++col) {
            EXPECT_EQ(m_seen->mask[row * kMaxLen + col], static_cast<float>(row * 100 + col))
                << "row " << row << ", col " << col;
        }
    }
}

TEST_F(VisionMergerTest, DetectsTheMaskByItsStructureNotByItsName) {
    build({"x"});
    EXPECT_FALSE(m_compiled->is_attention_mask(0));
    EXPECT_TRUE(m_compiled->is_attention_mask(1));

    set_inputs(4, 4, 0.5f);
    m_request->infer();
    expect_padded_keys_hidden(4, 0.5f);
}

TEST_F(VisionMergerTest, DoesNotTreatANamedInputWithoutAnSdpaAsTheMask) {
    auto make_without_sdpa = [](bool dynamic) {
        const ov::Dimension len = dynamic ? ov::Dimension::dynamic() : ov::Dimension(kMaxLen);
        auto hidden = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{len, kHidden});
        auto mask = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, len, len});
        mask->output(0).set_names({"attention_mask"});
        auto copy = std::make_shared<ov::op::v0::Relu>(hidden);
        return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(copy)},
                                           ov::ParameterVector{hidden, mask});
    };
    EXPECT_EQ(ov::npuw::find_attention_mask_inputs(make_without_sdpa(true)), (std::vector<bool>{false, false}));
}

namespace {
// q [1, 1, N, 4] and a mask [1, N, N]; `mask_path` builds what feeds the attn_mask input of the SDPA.
std::shared_ptr<ov::Model> make_sdpa_model(
    const std::function<ov::Output<ov::Node>(const ov::Output<ov::Node>&)>& mask_path) {
    auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, kHidden});
    auto mask = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, -1});
    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, q, q, mask_path(mask), false);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(sdpa)},
                                       ov::ParameterVector{q, mask});
}

ov::Output<ov::Node> unsqueeze_axis1(const ov::Output<ov::Node>& value) {
    return std::make_shared<ov::op::v0::Unsqueeze>(value, ov::op::v0::Constant::create(ov::element::i64, {1}, {1}));
}
}  // namespace

TEST(VisionMergerAttentionMaskTest, FollowsConvertAndUnsqueezeToTheSdpaMask) {
    const auto model = make_sdpa_model([](const ov::Output<ov::Node>& mask) {
        auto f16 = std::make_shared<ov::op::v0::Convert>(mask, ov::element::f16);
        auto f32 = std::make_shared<ov::op::v0::Convert>(f16, ov::element::f32);
        return unsqueeze_axis1(f32->output(0));
    });
    EXPECT_EQ(ov::npuw::find_attention_mask_inputs(model), (std::vector<bool>{false, true}));
}

TEST(VisionMergerAttentionMaskTest, RejectsAValueChangingOpOnThePath) {
    const auto model = make_sdpa_model([](const ov::Output<ov::Node>& mask) {
        auto zero = ov::op::v0::Constant::create(ov::element::f32, {}, {0.0f});
        auto keep = std::make_shared<ov::op::v1::Greater>(mask, zero);
        auto minus_inf = ov::op::v0::Constant::create(ov::element::f32, {}, {-std::numeric_limits<float>::infinity()});
        return unsqueeze_axis1(std::make_shared<ov::op::v1::Select>(keep, zero, minus_inf)->output(0));
    });
    EXPECT_EQ(ov::npuw::find_attention_mask_inputs(model), (std::vector<bool>{false, false}));
}

TEST(VisionMergerAttentionMaskTest, IgnoresAnInputThatOnlyFeedsTheQuery) {
    auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, kHidden});
    auto mask = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, -1});
    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, q, q, mask, false);
    const auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(sdpa)},
                                                   ov::ParameterVector{q, mask});
    EXPECT_EQ(ov::npuw::find_attention_mask_inputs(model), (std::vector<bool>{false, true}));
}

// The regular dispatch asks each submodel for its execution devices.
class CpuSubCompiledModel final : public MockSubCompiledModel {
public:
    using MockSubCompiledModel::MockSubCompiledModel;

    ov::Any get_property(const std::string& name) const override {
        return name == ov::execution_devices.name() ? ov::Any(std::vector<std::string>{"CPU"})
                                                    : MockSubCompiledModel::get_property(name);
    }
};

// The wrapper options must be consumed before the regular dispatch builds the plain CompiledModel.
TEST(VisionMergerDispatchTest, DisabledOptionsDoNotReachTheRegularCompiledModel) {
    const std::vector<ov::AnyMap> extra_options = {
        {{"NPUW_VISION_MERGER", "NO"}},
        {{"NPUW_VISION_MERGER_MAX_LEN", "512"}},
        {{"NPUW_VISION_MERGER", "NO"}, {"NPUW_VISION_MERGER_MAX_LEN", "512"}}};
    for (const auto& extra : extra_options) {
        auto plugin = std::make_shared<NullPlugin>();
        auto core = std::make_shared<testing::NiceMock<ov::MockICore>>();
        plugin->set_core(core);
        ON_CALL(*core, get_supported_property(testing::_, testing::_, testing::_))
            .WillByDefault([](const std::string&, const ov::AnyMap& properties, const bool) {
                return properties;
            });
        ON_CALL(*core, get_property(testing::_, testing::_, testing::_))
            .WillByDefault([](const std::string&, const std::string& name, const ov::AnyMap&) -> ov::Any {
                if (name == ov::available_devices.name()) {
                    return std::vector<std::string>{};
                }
                if (name == ov::intel_npu::compiler_version.name()) {
                    return int64_t{0};
                }
                if (name == ov::device::architecture.name()) {
                    return std::string{};
                }
                if (name == ov::supported_properties.name() || name == ov::internal::supported_properties.name()) {
                    return std::vector<ov::PropertyName>{};
                }
                return {};
            });
        ON_CALL(*core,
                compile_model(testing::Matcher<const std::shared_ptr<const ov::Model>&>(testing::_),
                              testing::Matcher<const std::string&>(testing::StrEq("CPU")),
                              testing::Matcher<const ov::AnyMap&>(testing::_)))
            .WillByDefault([plugin](const std::shared_ptr<const ov::Model>& submodel,
                                    const std::string&,
                                    const ov::AnyMap& props) {
                return ov::SoPtr<ov::ICompiledModel>{
                    std::make_shared<CpuSubCompiledModel>(std::const_pointer_cast<ov::Model>(submodel), plugin, props)};
            });

        ov::AnyMap props = {{"NPU_USE_NPUW", "YES"},
                            {"NPUW_DEVICES", "CPU"},
                            {"NPUW_UNFOLD_IREQS", "NO"},
                            {"NPUW_ATTN", "DYNAMIC"},
                            {"NPUW_FOLD", "YES"},
                            {"NPUW_ONLINE_PIPELINE", "REP"},
                            {"NPUW_ONLINE_ISOLATE", "ATTN"},
                            {"NPUW_ONLINE_KEEP_BLOCKS", "2"},
                            {"NPUW_ONLINE_KEEP_BLOCK_SIZE", "1"}};
        props.insert(extra.begin(), extra.end());
        std::shared_ptr<ov::npuw::ICompiledModel> compiled;
        ASSERT_NO_THROW(
            compiled =
                ov::npuw::ICompiledModel::create(ov::test::npuw::build_dynamic_attention_llm_model(), plugin, props));
        ASSERT_NE(compiled, nullptr);
        EXPECT_EQ(std::dynamic_pointer_cast<ov::npuw::VisionMergerCompiledModel>(compiled), nullptr);
    }
}
