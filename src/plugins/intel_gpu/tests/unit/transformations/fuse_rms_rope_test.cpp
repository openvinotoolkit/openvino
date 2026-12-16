// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/fuse_rms_rope.hpp"

#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/transpose.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"

namespace ov::test::intel_gpu {
namespace {

struct RmsRopeSpec {
    std::string name;
    ov::PartialShape input_shape{1, 4, -1, 256};
    ov::element::Type rms_in_type = ov::element::f16;
    ov::element::Type rms_out_type = ov::element::f16;
    ov::element::Type gamma_type = ov::element::f16;
    ov::Shape gamma_shape{256};
    ov::element::Type cos_sin_type = ov::element::f16;
    double epsilon = 1e-6;
    bool elementwise_affine = true;
    int64_t rms_axis = -1;
    size_t rotary_ndims = 64;
    size_t config_head_size = 64;
    size_t expected_head_size = 256;
    bool input_trans0213 = false;
    bool output_trans0213 = false;
    bool is_interleaved = false;
    bool input_interleaved = false;
    bool is_qwen = false;
    bool is_chatglm = false;
    bool is_ltx_video = false;
    bool support_2d_rope = false;
    bool support_3d_rope = false;
    int gather_position_arg_id = 0;
    size_t slice_start = 0;
    size_t slice_stop = 0;
    bool extra_rms_consumer = false;
    bool extra_view_consumer = false;
    bool add_transpose = false;
    bool dynamic_transpose_perm = false;
    std::vector<int64_t> transpose_perm{0, 2, 1, 3};
    bool add_reshape = false;
    bool reshape_special_zero = false;
    std::vector<int64_t> reshape_target{1, 1, 4, 256};
};

ov::op::internal::RoPE::Config make_rope_config(const RmsRopeSpec& spec, size_t head_size) {
    ov::op::internal::RoPE::Config cfg;
    cfg.head_cnt = 4;
    cfg.head_size = head_size;
    cfg.rotary_ndims = spec.rotary_ndims;
    cfg.input_trans0213 = spec.input_trans0213;
    cfg.output_trans0213 = spec.output_trans0213;
    cfg.is_interleaved = spec.is_interleaved;
    cfg.input_interleaved = spec.input_interleaved;
    cfg.is_qwen = spec.is_qwen;
    cfg.is_chatglm = spec.is_chatglm;
    cfg.is_ltx_video = spec.is_ltx_video;
    cfg.support_2d_rope = spec.support_2d_rope;
    cfg.support_3d_rope = spec.support_3d_rope;
    cfg.gather_position_arg_id = spec.gather_position_arg_id;
    cfg.slice_start = spec.slice_start;
    cfg.slice_stop = spec.slice_stop;
    return cfg;
}

ov::Output<ov::Node> append_views(ov::Output<ov::Node> cur,
                                  const RmsRopeSpec& spec,
                                  ov::ParameterVector& params,
                                  ov::OutputVector& extra_outputs) {
    if (spec.add_reshape) {
        auto pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{spec.reshape_target.size()}, spec.reshape_target);
        cur = std::make_shared<ov::op::v1::Reshape>(cur, pattern, spec.reshape_special_zero);
    }
    if (spec.add_transpose) {
        ov::Output<ov::Node> perm_out;
        if (spec.dynamic_transpose_perm) {
            auto perm_param = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{spec.transpose_perm.size()});
            params.push_back(perm_param);
            perm_out = perm_param;
        } else {
            perm_out = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{spec.transpose_perm.size()}, spec.transpose_perm);
        }
        cur = std::make_shared<ov::op::v1::Transpose>(cur, perm_out);
        if (spec.extra_view_consumer) {
            extra_outputs.push_back(cur);
        }
    }
    return cur;
}

std::shared_ptr<ov::Model> getModel(const RmsRopeSpec& spec) {
    auto x = std::make_shared<ov::op::v0::Parameter>(spec.rms_in_type, spec.input_shape);
    const int64_t cs_width = static_cast<int64_t>(spec.rotary_ndims > 0 ? spec.rotary_ndims : 64);
    auto cos = std::make_shared<ov::op::v0::Parameter>(spec.cos_sin_type, ov::PartialShape{1, 1, -1, cs_width});
    auto sin = std::make_shared<ov::op::v0::Parameter>(spec.cos_sin_type, ov::PartialShape{1, 1, -1, cs_width});
    ov::ParameterVector params{x, cos, sin};

    std::shared_ptr<ov::op::internal::RMS> rms;
    if (spec.elementwise_affine) {
        auto gamma = std::make_shared<ov::op::v0::Parameter>(spec.gamma_type, spec.gamma_shape);
        params.push_back(gamma);
        rms = std::make_shared<ov::op::internal::RMS>(x, gamma, spec.epsilon, spec.rms_out_type, spec.rms_axis);
    } else {
        rms = std::make_shared<ov::op::internal::RMS>(x, spec.epsilon, spec.rms_out_type, spec.rms_axis);
    }

    ov::OutputVector extra_outputs;
    ov::Output<ov::Node> cur = append_views(rms->output(0), spec, params, extra_outputs);

    ov::OutputVector rope_inputs{cur, cos, sin};
    auto rope = std::make_shared<ov::op::internal::RoPE>(rope_inputs, make_rope_config(spec, spec.config_head_size));

    ov::OutputVector outputs{rope};
    if (spec.extra_rms_consumer) {
        outputs.push_back(rms);
    }
    outputs.insert(outputs.end(), extra_outputs.begin(), extra_outputs.end());
    return std::make_shared<ov::Model>(outputs, params);
}

std::shared_ptr<ov::Model> getModelRef(const RmsRopeSpec& spec) {
    auto x = std::make_shared<ov::op::v0::Parameter>(spec.rms_in_type, spec.input_shape);
    const int64_t cs_width = static_cast<int64_t>(spec.rotary_ndims);
    auto cos = std::make_shared<ov::op::v0::Parameter>(spec.cos_sin_type, ov::PartialShape{1, 1, -1, cs_width});
    auto sin = std::make_shared<ov::op::v0::Parameter>(spec.cos_sin_type, ov::PartialShape{1, 1, -1, cs_width});
    auto gamma = std::make_shared<ov::op::v0::Parameter>(spec.gamma_type, spec.gamma_shape);
    ov::ParameterVector params{x, cos, sin, gamma};

    ov::OutputVector extra_outputs;
    ov::Output<ov::Node> cur = append_views(x->output(0), spec, params, extra_outputs);

    auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{cur, cos, sin, gamma},
                                                         make_rope_config(spec, spec.expected_head_size));
    rope->get_rt_info()[ov::intel_gpu::fuse_rms_rope_epsilon_key] = static_cast<float>(spec.epsilon);

    return std::make_shared<ov::Model>(ov::OutputVector{rope}, params);
}

class FuseRMSRoPEBaseTest : public TransformationTestsF {
public:
    FuseRMSRoPEBaseTest() {
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::intel_gpu::FuseRMSRoPE>();
    }
};

class FuseRMSRoPEPositiveTest : public FuseRMSRoPEBaseTest, public testing::WithParamInterface<RmsRopeSpec> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<RmsRopeSpec>& info) {
        return info.param.name;
    }
};

class FuseRMSRoPENegativeTest : public FuseRMSRoPEBaseTest, public testing::WithParamInterface<RmsRopeSpec> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<RmsRopeSpec>& info) {
        return info.param.name;
    }
};

std::vector<RmsRopeSpec> make_positive_cases() {
    std::vector<RmsRopeSpec> cases;

    {
        RmsRopeSpec spec;
        spec.name = "FullHead";
        spec.input_shape = {1, 4, -1, 128};
        spec.gamma_shape = {128};
        spec.rotary_ndims = 128;
        spec.config_head_size = 128;
        spec.expected_head_size = 128;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "PartialHead256Rotary64";
        spec.input_shape = {1, 16, -1, 256};
        spec.gamma_shape = {256};
        spec.rotary_ndims = 64;
        spec.config_head_size = 64;
        spec.expected_head_size = 256;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "PartialWithInputTrans0213";
        spec.input_shape = {1, -1, 16, 256};
        spec.gamma_shape = {256};
        spec.rotary_ndims = 64;
        spec.config_head_size = 64;
        spec.expected_head_size = 256;
        spec.input_trans0213 = true;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "PartialExplicitPositiveLastAxis";
        spec.input_shape = {1, 16, -1, 256};
        spec.gamma_shape = {256};
        spec.rms_axis = 3;
        spec.rotary_ndims = 64;
        spec.config_head_size = 64;
        spec.expected_head_size = 256;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "PartialThroughReshapeAndTransposeViews";
        spec.input_shape = {1, 4, 256};
        spec.gamma_shape = {1, 1, 256};
        spec.rms_axis = 2;
        spec.rotary_ndims = 64;
        spec.config_head_size = 64;
        spec.expected_head_size = 256;
        spec.add_reshape = true;
        spec.reshape_target = {1, 1, 4, 256};
        spec.add_transpose = true;
        spec.transpose_perm = {0, 2, 1, 3};
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "PartialThroughDynamicReshapeSpecialZero";
        spec.input_shape = {-1, 4, 256};
        spec.gamma_shape = {256};
        spec.rotary_ndims = 64;
        spec.config_head_size = 64;
        spec.expected_head_size = 256;
        spec.add_reshape = true;
        spec.reshape_special_zero = true;
        spec.reshape_target = {1, -1, 4, 256};
        spec.add_transpose = true;
        spec.transpose_perm = {0, 2, 1, 3};
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "PartialNonVectorAlignedTail";
        spec.input_shape = {1, 4, 8, 72};
        spec.gamma_shape = {72};
        spec.rotary_ndims = 64;
        spec.config_head_size = 64;
        spec.expected_head_size = 72;
        cases.push_back(spec);
    }

    return cases;
}

std::vector<RmsRopeSpec> make_negative_cases() {
    std::vector<RmsRopeSpec> cases;

    {
        RmsRopeSpec spec;
        spec.name = "UnalignedRotaryNdims";
        spec.input_shape = {1, 4, 8, 128};
        spec.gamma_shape = {128};
        spec.rotary_ndims = 48;
        spec.config_head_size = 48;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "ZeroRotaryNdims";
        spec.rotary_ndims = 0;
        spec.config_head_size = 256;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "RotaryNdimsExceedingHeadSize";
        spec.input_shape = {1, 4, 8, 64};
        spec.gamma_shape = {64};
        spec.rotary_ndims = 128;
        spec.config_head_size = 64;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "DynamicHeadSize";
        spec.input_shape = {1, 4, -1, -1};
        spec.gamma_shape = {256};
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "GammaSizeMismatch";
        spec.input_shape = {1, 4, 8, 256};
        spec.gamma_shape = {64};
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "GammaNonLastDimensionBroadcast";
        spec.input_shape = {1, 4, 256, 256};
        spec.gamma_shape = {256, 1};
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "GammaRankExceedsFour";
        spec.input_shape = {1, 1, 1, 4, 256};
        spec.gamma_shape = {1, 1, 1, 1, 256};
        spec.add_reshape = true;
        spec.reshape_target = {1, 4, 1, 256};
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "NonF16Data";
        spec.rms_in_type = ov::element::f32;
        spec.rms_out_type = ov::element::f32;
        spec.gamma_type = ov::element::f32;
        spec.cos_sin_type = ov::element::f32;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "F32RmsInputWithF16Output";
        spec.rms_in_type = ov::element::f32;
        spec.rms_out_type = ov::element::f16;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "F16RmsInputWithF32Output";
        spec.rms_in_type = ov::element::f16;
        spec.rms_out_type = ov::element::f32;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "NonF16CosSin";
        spec.cos_sin_type = ov::element::f32;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "NonLastPositiveRmsAxis";
        spec.input_shape = {1, 256, 4, 256};
        spec.rms_axis = 1;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "NonLastNegativeRmsAxis";
        spec.input_shape = {1, 4, 256, 256};
        spec.rms_axis = -2;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "NoAffineGamma";
        spec.elementwise_affine = false;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "MultipleRmsConsumers";
        spec.extra_rms_consumer = true;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "MultipleViewConsumers";
        spec.input_shape = {1, 8, 4, 256};
        spec.add_transpose = true;
        spec.transpose_perm = {0, 2, 1, 3};
        spec.extra_view_consumer = true;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "TransposeMovingLastAxis";
        spec.input_shape = {1, 4, 256, 8};
        spec.gamma_shape = {8};
        spec.add_transpose = true;
        spec.transpose_perm = {0, 1, 3, 2};
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "EmptyTransposePerm";
        spec.input_shape = {256, 4, 1, 256};
        spec.add_transpose = true;
        spec.transpose_perm = {};
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "NonConstantTransposePerm";
        spec.input_shape = {1, 8, 4, 256};
        spec.add_transpose = true;
        spec.dynamic_transpose_perm = true;
        spec.transpose_perm = {0, 2, 1, 3};
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "ReshapeChangingLastDim";
        spec.input_shape = {1, 1, 1024};
        spec.gamma_shape = {1024};
        spec.add_reshape = true;
        spec.reshape_target = {1, 4, 1, 256};
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "IsInterleaved";
        spec.is_interleaved = true;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "InputInterleaved";
        spec.input_interleaved = true;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "OutputTrans0213";
        spec.output_trans0213 = true;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "IsQwen";
        spec.is_qwen = true;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "IsChatglm";
        spec.is_chatglm = true;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "IsLtxVideo";
        spec.is_ltx_video = true;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "Support2dRope";
        spec.support_2d_rope = true;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "Support3dRope";
        spec.support_3d_rope = true;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "SlicedRope";
        spec.slice_start = 0;
        spec.slice_stop = 256;
        cases.push_back(spec);
    }
    {
        RmsRopeSpec spec;
        spec.name = "GatherPositionArg";
        spec.gather_position_arg_id = 3;
        cases.push_back(spec);
    }

    return cases;
}

}  // namespace

TEST_P(FuseRMSRoPEPositiveTest, FusesMatchingSubgraph) {
    const auto& spec = GetParam();
    model = getModel(spec);
    model_ref = getModelRef(spec);
}

INSTANTIATE_TEST_SUITE_P(FuseRMSRoPE,
                         FuseRMSRoPEPositiveTest,
                         testing::ValuesIn(make_positive_cases()),
                         FuseRMSRoPEPositiveTest::getTestCaseName);

TEST_P(FuseRMSRoPENegativeTest, RejectsUnsupportedSubgraph) {
    model = getModel(GetParam());
}

INSTANTIATE_TEST_SUITE_P(FuseRMSRoPE,
                         FuseRMSRoPENegativeTest,
                         testing::ValuesIn(make_negative_cases()),
                         FuseRMSRoPENegativeTest::getTestCaseName);

TEST_F(FuseRMSRoPEBaseTest, IdempotentOnRepeatedApplication) {
    RmsRopeSpec spec;
    spec.name = "Idempotent";
    spec.input_shape = {1, 16, -1, 256};
    spec.gamma_shape = {256};
    spec.rotary_ndims = 64;
    spec.config_head_size = 64;
    spec.expected_head_size = 256;
    model = getModel(spec);
    model_ref = getModelRef(spec);
    manager.register_pass<ov::intel_gpu::FuseRMSRoPE>();
}

}  // namespace ov::test::intel_gpu
