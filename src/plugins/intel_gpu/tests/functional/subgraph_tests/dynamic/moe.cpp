// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <sstream>

#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/node_builders/moe_builders.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/pass/serialize.hpp"
#ifdef OV_GPU_WITH_OCL_RT
#    include "openvino/runtime/intel_gpu/ocl/ocl.hpp"
#endif
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace {
using ov::test::InputShape;
using ov::test::MoEActivationType;
using ov::test::MoERoutingType;

enum class MoePatternType { GEMM3, GEMM2 };

struct MoeTestShapeParams {
    InputShape data_shape;
    size_t topk;
    size_t number_of_experts;
    size_t intermediate_size;
};

static const char* routing_type_str(MoERoutingType rt) {
    switch (rt) {
    case MoERoutingType::SOFTMAX:
        return "Softmax";
    case MoERoutingType::SIGMOID_BIAS:
        return "SigmoidBias";
    default:
        OPENVINO_THROW("Unsupported MoERoutingType");
    }
}

static const char* pattern_type_str(MoePatternType pt) {
    return pt == MoePatternType::GEMM3 ? "GEMM3" : "GEMM2";
}

using MoECompressedParams = std::tuple<MoeTestShapeParams,
                                       MoePatternType,
                                       MoERoutingType,
                                       ov::element::Type,                   // weights_precision
                                       ov::element::Type,                   // decompression_precision
                                       ov::element::Type,                   // scale_precision
                                       ov::test::utils::DecompressionType,  // multiply type
                                       ov::test::utils::DecompressionType,  // subtract type
                                       bool,                                // reshape_on_decompression
                                       int,                                 // group_size
                                       size_t,                              // gate_idx (2-GEMM only)
                                       bool,                                // force_gather_matmul
                                       MoEActivationType,                   // gate activation type (GEMM3 only)
                                       bool,                                // use_per_expert_scale (GEMM3+SOFTMAX only)
                                       bool,                                // use_layernorm_multiply (gemma4 pattern)
                                       bool>;                               // use_weight_decompression (false = uncompressed FP16)

class MoECompressedFusionTest : public testing::WithParamInterface<MoECompressedParams>, virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MoECompressedParams>& info) {
        const auto& [moe_params, pattern_type, routing_type, wp, dp, sp, dm, ds, rd, gs, gi, fgm, act, pes, lnm, uwd] = info.param;
        std::ostringstream result;
        result << "IS=" << ov::test::utils::partialShape2str({moe_params.data_shape.first}) << "_";
        result << "TS=";
        for (const auto& s : moe_params.data_shape.second)
            result << ov::test::utils::vec2str(s) << ",";
        result << "topk=" << moe_params.topk << "_";
        result << "experts=" << moe_params.number_of_experts << "_";
        result << "inter=" << moe_params.intermediate_size << "_";
        result << "pattern=" << pattern_type_str(pattern_type) << "_";
        result << "routing=" << routing_type_str(routing_type) << "_";
        result << "WP=" << wp << "_";
        result << "DP=" << dp << "_";
        result << "SP=" << sp << "_";
        result << "DM=" << dm << "_";
        result << "DS=" << ds << "_";
        result << "RD=" << rd << "_";
        result << "GS=" << gs << "_";
        result << "GI=" << gi << "_";
        result << "FGM=" << fgm << "_";
        result << "act=" << (act == MoEActivationType::GELU ? "GELU" : act == MoEActivationType::GELU_ERF ? "GELU_ERF" : "SWISH") << "_";
        result << "PES=" << pes << "_";
        result << "LNM=" << lnm << "_";
        result << "UWD=" << uwd;
        return result.str();
    }

protected:
    void SetUp() override {
        const auto& [moe_params, pattern_type, routing_type, wp, dp, sp, dm, ds, rd, gs, gi, fgm, act, pes, lnm, uwd] = GetParam();
        if (fgm) {
            set_disable_moe_fusion();
        }
        targetDevice = ov::test::utils::DEVICE_GPU;
        // MoE fusion (and the GatherMatmul-based fallback) is gated on supports_immad.
        const auto caps = core->get_property(targetDevice, ov::device::capabilities);
        if (std::find(caps.begin(), caps.end(), ov::intel_gpu::capability::HW_MATMUL) == caps.end()) {
            GTEST_SKIP() << "MoE pipeline requires a systolic GPU (HW_MATMUL capability)";
        }
        inType = outType = inference_precision = ov::element::f16;
        // Cascaded matmul+clamp+swish chains exceed default per-op f16 epsilon.
        abs_threshold = 1.0;
        rel_threshold = 0.01;

        // INSTANTIATE blocks below never produce GEMM2 + non-softmax; fail loudly if that ever changes.
        if (pattern_type == MoePatternType::GEMM2 && routing_type != MoERoutingType::SOFTMAX) {
            FAIL() << "2-GEMM pattern with non-softmax routing must not be instantiated";
        }
        init_input_shapes({moe_params.data_shape});
        const ov::test::MoePatternParams shape_params{moe_params.data_shape.first, moe_params.topk, moe_params.number_of_experts, moe_params.intermediate_size};

        if (pattern_type == MoePatternType::GEMM3) {
            function = ov::test::initMoE3GeMMSubgraph(shape_params,
                                                      model_precision,   // data_precision
                                                      wp,                // weights_precision
                                                      uwd,               // use_weight_decompression
                                                      dp,                // decompression_precision
                                                      sp,                // scale_precision
                                                      dm,                // decompression_multiply_type
                                                      ds,                // decompression_subtract_type
                                                      rd,                // reshape_on_decompression
                                                      gs,                // group_size
                                                      routing_type,
                                                      act,   // activation_type
                                                      pes,   // use_per_expert_scale
                                                      lnm);  // use_layernorm_multiply
        } else {
            ASSERT_TRUE(act == MoEActivationType::SWISH) << "2-GEMM pattern only supports Swish activation";
            ASSERT_TRUE(pes == false) << "2-GEMM pattern doesn't support per-expert scale";
            ASSERT_TRUE(lnm == false) << "2-GEMM pattern doesn't support layernorm multiply";
            function = ov::test::initMoE2GeMMSubgraph(shape_params,
                                                      model_precision,   // data_precision
                                                      wp,                // weights_precision
                                                      uwd,               // use_weight_decompression
                                                      dp,                // decompression_precision
                                                      sp,                // scale_precision
                                                      dm,                // decompression_multiply_type
                                                      ds,                // decompression_subtract_type
                                                      rd,                // reshape_on_decompression
                                                      gs,                // group_size
                                                      gi);               // gate_idx
        }
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& params = function->get_parameters();
        ASSERT_EQ(params.size(), 1);
        // RMSNorm output ≈ N(0,1); needed to exercise swish/SwiGLU on negative inputs.
        // Uncompressed experts (see moe_params_smoke_uncompressed) use a smaller input to
        // keep the gate/up/down accumulations within the f16 range.
        const float stddev = std::get<15>(GetParam()) ? 1.0f : 0.05f;
        inputs.insert({params[0],
                       ov::test::utils::create_and_fill_tensor_normal_distribution(params[0]->get_element_type(),
                                                                                   target_input_static_shapes[0],
                                                                                   /*mean=*/0.0f,
                                                                                   stddev,
                                                                                   /*seed=*/1234)});
    }

    void validate() override {
        ov::test::SubgraphBaseTest::validate();
        const auto pattern_type = std::get<1>(GetParam());
        const auto force_gather_matmul = std::get<11>(GetParam());
        const auto use_per_expert_scale = std::get<13>(GetParam());
        const auto layer_norm_mul = std::get<14>(GetParam());
        const auto use_weight_decompression = std::get<15>(GetParam());
        if (!use_weight_decompression) {
            // Uncompressed experts: the compressed-only expert chain is rejected, so the
            // dense Tile/MatMul ops run natively. moe_router_fused is independent and may still run.
            ov::test::CheckNumberOfNodesWithType(compiledModel, "moe_3gemm_fused_compressed", 0);
            ov::test::CheckNumberOfNodesWithType(compiledModel, "gather_matmul", 0);
            return;
        }
        if (force_gather_matmul) {
            // GEMM3: gate, up, down → 3 GatherMatmul ops; GEMM2: fused gate_up + down → 2.
            ov::test::CheckNumberOfNodesWithType(compiledModel, "gather_matmul", pattern_type == MoePatternType::GEMM3 ? 3 : 2);
        } else {
            // GEMM3 → single fused moe_3gemm_fused_compressed; GEMM2 → gate_up + down = 2 moe_gemm ops.
            ov::test::CheckNumberOfNodesWithType(compiledModel,
                                                 pattern_type == MoePatternType::GEMM3 ? "moe_3gemm_fused_compressed" : "moe_gemm",
                                                 pattern_type == MoePatternType::GEMM3 ? 1 : 2);
        }
        if (pattern_type == MoePatternType::GEMM3) {
            ov::test::CheckNumberOfNodesWithType(compiledModel, "moe_router_fused", 1);
            // Additional check to make sure that there are no extra scales on the routing path
            // Even if the original model has this scale, FuseMoERouterScale pass must fuse it into the MOECompressed op
            if (!force_gather_matmul) {
                size_t expected_eltwise_count = 0;
                // Note: use_per_expert_scale adds 2 scales: before routing matmul and after router output,
                // the second one is fused into MoE by FuseMoERouterScale
                if (use_per_expert_scale) {
                    expected_eltwise_count += 1;
                }
                if (layer_norm_mul) {
                    expected_eltwise_count += 1;
                }
                ov::test::CheckNumberOfNodesWithType(compiledModel, "Eltwise", expected_eltwise_count);
            }
        }
    }

    void TearDown() override {
        ov::test::SubgraphBaseTest::TearDown();
        if (std::get<11>(GetParam())) {
            unset_disable_moe_fusion();
        }
    }

    // Element type of the model activations, can be changed by derived fixtures before SetUp()
    ov::element::Type model_precision = ov::element::f32;

private:
    static void set_disable_moe_fusion() {
#ifdef _WIN32
        _putenv_s("OV_GPU_MOE_DISABLE_FUSION", "1");
#else
        ::setenv("OV_GPU_MOE_DISABLE_FUSION", "1", 1);
#endif
    }

    static void unset_disable_moe_fusion() {
#ifdef _WIN32
        _putenv_s("OV_GPU_MOE_DISABLE_FUSION", "");
#else
        ::unsetenv("OV_GPU_MOE_DISABLE_FUSION");
#endif
    }
};

TEST_P(MoECompressedFusionTest, Inference) {
    run();
}

// offload ratio, weights precision, zero point type, model read with mmap
using MoECompressedOffloadParams = std::tuple<size_t, ov::element::Type, ov::test::utils::DecompressionType, bool>;

// The experts are streamed from the weights file on demand, so the model has to be read from a file.
class MoECompressedOffloadTest : public testing::WithParamInterface<MoECompressedOffloadParams>, virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MoECompressedOffloadParams>& info) {
        const auto& [offload_ratio, wp, ds, mmap] = info.param;
        std::ostringstream result;
        result << "OR=" << offload_ratio << "_WP=" << wp << "_DS=" << ds << "_mmap=" << mmap;
        return result.str();
    }

protected:
    static constexpr int64_t hidden_size = 256;
    static constexpr size_t expert_count = 8;
    static constexpr int32_t experts_per_token = 4;

    void SetUp() override {
        const auto& [offload_ratio, wp, ds, mmap] = GetParam();
        targetDevice = ov::test::utils::DEVICE_GPU;
        const auto caps = core->get_property(targetDevice, ov::device::capabilities);
        if (std::find(caps.begin(), caps.end(), ov::intel_gpu::capability::HW_MATMUL) == caps.end()) {
            GTEST_SKIP() << "MoE pipeline requires a systolic GPU (HW_MATMUL capability)";
        }
        inType = outType = inference_precision = ov::element::f16;
        // Without a zero point the weights are not centered and the outputs are ~20x larger (up to 0.5), so is the f16 error
        abs_threshold = ds == ov::test::utils::DecompressionType::empty ? 1e-2 : 1e-3;
        rel_threshold = 0.025;
        const ov::test::MoePatternParams moe_params{{-1, -1, hidden_size}, experts_per_token, expert_count, 512};
        // Prefill, then decode steps on the batched GEMV, which falls back to the per-expert loop when the LRU holds
        // fewer experts than top_k
        init_input_shapes({{moe_params.data_shape, {{1, 40, 256}, {1, 1, 256}, {1, 4, 256}}}});
        function = ov::test::initMoE3GeMMSubgraph(moe_params,
                                                  ov::element::f16,
                                                  wp,
                                                  true,
                                                  ov::element::f16,
                                                  ov::element::f16,
                                                  ov::test::utils::DecompressionType::full,
                                                  ds,
                                                  false,  // Keep serialized scales/ZPs in their broadcast shapes.
                                                  128);

        configure_moe_model();
                functionRefs = function->clone();

        const auto file_prefix = ov::test::utils::generateTestFilePrefix();
        xml_path = file_prefix + ".xml";
        bin_path = file_prefix + ".bin";
        ov::pass::Serialize(xml_path, bin_path).run_on_model(function);
        function = core->read_model(xml_path, bin_path, {ov::enable_mmap(mmap)});
        configuration = {ov::hint::inference_precision(ov::element::f16),
                         ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
                         ov::hint::dynamic_quantization_group_size(0),
                         ov::intel_gpu::offload_ratio(offload_ratio),
                         ov::weights_path(bin_path)};
    }

    virtual void configure_moe_model() {}

    void compile_model() override {
        // The experts that are offloaded must not be allocated: compare with the same model fully resident, after compilation and
        // after the first inference (the slot buffers of a dynamic model are allocated then)
        auto resident_configuration = configuration;
        resident_configuration[ov::intel_gpu::offload_ratio.name()] = size_t{0};
        const auto resident_usage = get_compile_and_inference_memory_usage(resident_configuration);
        const auto offloaded_usage = get_compile_and_inference_memory_usage(configuration);
        ASSERT_LT(offloaded_usage.first, resident_usage.first) << "The experts were not offloaded";
        ASSERT_LT(offloaded_usage.second, resident_usage.second) << "The experts were not offloaded";

        ov::test::SubgraphBaseTest::compile_model();
        ov::test::CheckNumberOfNodesWithType(compiledModel, "moe_3gemm_fused_compressed", 1);
    }

    std::pair<uint64_t, uint64_t> get_compile_and_inference_memory_usage(const ov::AnyMap& config) {
        const auto before = get_memory_usage();
        auto model = core->compile_model(function, targetDevice, config);
        const auto compiled = get_memory_usage() - before;
        auto request = model.create_infer_request();
        request.set_input_tensor(
            ov::test::utils::create_and_fill_tensor_normal_distribution(ov::element::f16, targetStaticShapes.front().front(), 0.0f, 0.05f, 1234));
        request.infer();
        return {compiled, get_memory_usage() - before};
    }

    uint64_t get_memory_usage() {
        uint64_t total = 0;
        for (const auto& [type, bytes] : core->get_property(targetDevice, ov::intel_gpu::memory_statistics)) {
            total += bytes;
        }
        return total;
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& parameter = function->get_parameters().at(0);
        // Bound FP16 accumulation error so this test isolates offloaded constant loading.
        inputs.insert(
            {parameter, ov::test::utils::create_and_fill_tensor_normal_distribution(ov::element::f16, target_input_static_shapes.at(0), 0.0f, 0.05f, 1234)});
    }

    void TearDown() override {
        ov::test::SubgraphBaseTest::TearDown();
        // The model and the compiled model keep the weights file mapped/open, which blocks its removal on Windows
        inferRequest = {};
        compiledModel = {};
        function.reset();
        ov::test::utils::removeIRFiles(xml_path, bin_path);
    }

private:
    std::string xml_path;
    std::string bin_path;
};

TEST_P(MoECompressedOffloadTest, Inference) {
    run();
}

class MoELearnedPredictorSetupTest : public MoECompressedOffloadTest {};

TEST_P(MoELearnedPredictorSetupTest, ValidatesPredictorBeforeInference) {
    configuration["GPU_LES_PREDICTOR"] = function;
    configuration["GPU_MOE_LOOKAHEAD_PREFETCH"] = false;
    auto compiled = core->compile_model(function, targetDevice, configuration);
    std::stringstream blob;
    compiled.export_model(blob);

    configuration["GPU_MOE_LOOKAHEAD_PREFETCH"] = true;
    const auto missing_heads = testing::HasSubstr("LES predictor: no les_experts.<layer> outputs");
    OV_EXPECT_THROW(core->compile_model(function, targetDevice, configuration), ov::Exception, missing_heads);
    OV_EXPECT_THROW(core->import_model(blob, targetDevice, configuration), ov::Exception, missing_heads);
}

INSTANTIATE_TEST_SUITE_P(smoke_GPU,
                         MoELearnedPredictorSetupTest,
                         ::testing::Values(MoECompressedOffloadParams{50, ov::element::u4, ov::test::utils::DecompressionType::full, true}),
                         MoECompressedOffloadTest::getTestCaseName);

#if defined(OV_GPU_WITH_OCL_RT) && defined(ENABLE_ONEDNN_FOR_GPU)
class MoELearnedPredictorImportTest : public MoECompressedOffloadTest {
protected:
    void configure_moe_model() override {
        auto second = function->clone();
        second->get_parameters().front()->output(0).replace(function->get_results().front()->input_value(0));
        function = std::make_shared<ov::Model>(second->get_results(), function->get_parameters());
    }

    std::shared_ptr<ov::Model> make_predictor(size_t predictor_experts) const;
};

std::shared_ptr<ov::Model> MoELearnedPredictorImportTest::make_predictor(size_t predictor_experts) const {
    const ov::PartialShape head_input_shape{-1, hidden_size};
    auto current = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, head_input_shape);
    auto previous = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, head_input_shape);
    previous->set_friendly_name("previous");
    auto weights = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{predictor_experts, hidden_size}, {0.01F});
    auto current_logits = std::make_shared<ov::op::v0::MatMul>(current, weights, false, true);
    auto previous_logits = std::make_shared<ov::op::v0::MatMul>(previous, weights, false, true);
    auto logits = std::make_shared<ov::op::v1::Add>(current_logits, previous_logits);
    auto scores = std::make_shared<ov::op::v0::Sigmoid>(logits);
    auto bias = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{predictor_experts}, {0.0F});
    auto selection = std::make_shared<ov::op::v1::Add>(scores, bias);
    auto top_k = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {experts_per_token});
    ov::ResultVector results;
    for (size_t layer = 0; layer < 2; ++layer) {
        auto topk = std::make_shared<ov::op::v1::TopK>(selection, top_k, -1, "max", "value");
        topk->output(1).get_tensor().set_names({"les_experts." + std::to_string(layer)});
        results.push_back(std::make_shared<ov::op::v0::Result>(topk->output(1)));
    }
    return std::make_shared<ov::Model>(results, ov::ParameterVector{current, previous});
}

TEST_P(MoELearnedPredictorImportTest, ExternalLesPredictorMustBeReattachedOnImport) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!core->get_default_context(targetDevice).is<ov::intel_gpu::ocl::ClContext>()) {
        GTEST_SKIP() << "LES requires the OpenCL runtime";
    }

    configuration.insert(ov::num_streams(1));
    configuration.insert(ov::intel_gpu::moe_lookahead_prefetch(true));
    auto with_predictor = configuration;
    with_predictor.insert(ov::intel_gpu::les_predictor(make_predictor(expert_count)));
    auto compiled = core->compile_model(function, targetDevice, with_predictor);
    ov::test::CheckNumberOfNodesWithType(compiled, "moe_3gemm_fused_compressed", 2);

    std::ostringstream blob(std::ios::out | std::ios::binary);
    compiled.export_model(blob);
    const auto bytes = blob.str();
    std::istringstream without_predictor(bytes, std::ios::in | std::ios::binary);
    OV_EXPECT_THROW(core->import_model(without_predictor, targetDevice, configuration),
                    ov::Exception,
                    testing::HasSubstr("Importing this compiled blob requires GPU_LES_PREDICTOR"));

    std::istringstream with_reattachment(bytes, std::ios::in | std::ios::binary);
    auto imported = core->import_model(with_reattachment, targetDevice, with_predictor);
    std::ostringstream reexported(std::ios::out | std::ios::binary);
    imported.export_model(reexported);
    std::istringstream without_reattachment(reexported.str(), std::ios::in | std::ios::binary);
    OV_EXPECT_THROW(core->import_model(without_reattachment, targetDevice, configuration),
                    ov::Exception,
                    testing::HasSubstr("Importing this compiled blob requires GPU_LES_PREDICTOR"));
}

TEST_P(MoELearnedPredictorImportTest, RejectsMismatchedPredictorExpertCount) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    if (!core->get_default_context(targetDevice).is<ov::intel_gpu::ocl::ClContext>()) {
        GTEST_SKIP() << "LES requires the OpenCL runtime";
    }

    configuration.insert(ov::num_streams(1));
    configuration.insert(ov::intel_gpu::moe_lookahead_prefetch(true));
    configuration.insert(ov::intel_gpu::les_predictor(make_predictor(expert_count + 1)));
    OV_EXPECT_THROW(core->compile_model(function, targetDevice, configuration),
                    ov::Exception,
                    testing::HasSubstr("does not match the model: experts 9 vs 8, hidden 256 vs 256"));
}

INSTANTIATE_TEST_SUITE_P(smoke_GPU,
                         MoELearnedPredictorImportTest,
                         ::testing::Values(MoECompressedOffloadParams{50, ov::element::u4, ov::test::utils::DecompressionType::full, true}),
                         MoECompressedOffloadTest::getTestCaseName);
#endif

// An offloaded layer supports a single stream: more streams are rejected at compilation, not at the first inference
TEST_P(MoECompressedOffloadTest, SingleStream) {
    auto explicit_streams = configuration;
    explicit_streams[ov::num_streams.name()] = ov::streams::Num(2);
    OV_EXPECT_THROW(core->compile_model(function, targetDevice, explicit_streams), ov::Exception, testing::HasSubstr("supports a single stream only"));

    auto throughput = configuration;
    throughput[ov::hint::performance_mode.name()] = ov::hint::PerformanceMode::THROUGHPUT;
    OV_EXPECT_THROW(core->compile_model(function, targetDevice, throughput), ov::Exception, testing::HasSubstr("supports a single stream only"));
}

// OFFLOAD_RATIO 50 keeps 4 of the 8 experts resident (= top_k), 75 keeps 2, so every step falls back.
// A scalar zero point is supported for u3 weights only
INSTANTIATE_TEST_SUITE_P(smoke_MoE3GemmCompressedOffload_u3,
                         MoECompressedOffloadTest,
                         ::testing::Combine(::testing::Values(size_t{50}, size_t{75}),
                                            ::testing::Values(ov::element::u3),
                                            ::testing::Values(ov::test::utils::DecompressionType::full,
                                                              ov::test::utils::DecompressionType::scalar,
                                                              ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(true)),
                         MoECompressedOffloadTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MoE3GemmCompressedOffload,
                         MoECompressedOffloadTest,
                         ::testing::Combine(::testing::Values(size_t{50}, size_t{75}),
                                            ::testing::Values(ov::element::u8, ov::element::u4),
                                            ::testing::Values(ov::test::utils::DecompressionType::full, ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(true)),
                         MoECompressedOffloadTest::getTestCaseName);

// Without mmap every constant is read into its own buffer, with the file offset in its descriptor
INSTANTIATE_TEST_SUITE_P(smoke_MoE3GemmCompressedOffload_no_mmap,
                         MoECompressedOffloadTest,
                         ::testing::Combine(::testing::Values(size_t{50}),
                                            ::testing::Values(ov::element::u8, ov::element::u4, ov::element::u3),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(false)),
                         MoECompressedOffloadTest::getTestCaseName);

// GatherMatmul and fused MoE kernels support only f16 activations, so the MoE pipeline must be applied
// only if the activations are f16 after ConvertPrecision, regardless of OV_GPU_MOE_DISABLE_FUSION.
// Note: with dynamic inference precision, the model precision is kept.
class MoECompressedPrecisionTest : public MoECompressedFusionTest {
protected:
    MoECompressedPrecisionTest(ov::element::Type model_prc, ov::element::Type infer_prc) : infer_prc(infer_prc) {
        model_precision = model_prc;
    }

    void SetUp() override {
        MoECompressedFusionTest::SetUp();
        inType = outType = model_precision;
        configuration[ov::hint::inference_precision.name()] = infer_prc.get_type_name();
    }

    void validate() override {
        const auto activations_prc = infer_prc == ov::element::dynamic ? model_precision : infer_prc;
        if (activations_prc == ov::element::f16) {
            MoECompressedFusionTest::validate();
            return;
        }
        ov::test::SubgraphBaseTest::validate();
        for (const auto& type : {"gather_matmul", "moe_3gemm_fused_compressed", "moe_gemm", "moe_router_fused"}) {
            ov::test::CheckNumberOfNodesWithType(compiledModel, type, 0);
        }
    }

private:
    ov::element::Type infer_prc;
};

class MoECompressedF32Test : public MoECompressedPrecisionTest {
public:
    MoECompressedF32Test() : MoECompressedPrecisionTest(ov::element::f32, ov::element::f32) {}
};

class MoECompressedDynamicPrecisionF32ModelTest : public MoECompressedPrecisionTest {
public:
    MoECompressedDynamicPrecisionF32ModelTest() : MoECompressedPrecisionTest(ov::element::f32, ov::element::dynamic) {}
};

class MoECompressedDynamicPrecisionF16ModelTest : public MoECompressedPrecisionTest {
public:
    MoECompressedDynamicPrecisionF16ModelTest() : MoECompressedPrecisionTest(ov::element::f16, ov::element::dynamic) {}
};

TEST_P(MoECompressedF32Test, Inference) {
    run();
}

TEST_P(MoECompressedDynamicPrecisionF32ModelTest, Inference) {
    run();
}

TEST_P(MoECompressedDynamicPrecisionF16ModelTest, Inference) {
    run();
}

const std::vector<MoERoutingType> routing_types = {MoERoutingType::SOFTMAX, MoERoutingType::SIGMOID_BIAS};

const std::vector<MoeTestShapeParams> moe_params_smoke = {
    {
        // TODO: batch>1 trips a pre-existing master bug (moe_mask_gen vs moe_gather/scatter has_batch_dim mismatch → OOB).
        {{-1, -1, 256}, {{1, 30, 256}, {1, 2, 256}, {1, 24, 256}}},  // data_shape,
                                                                     // seq_len=dynamic, hidden_size=256
        4,                                                           // topk
        8,                                                           // number_of_experts
        512                                                          // intermediate_size
    },
    {
        {{-1, -1, 128}, {{1, 32, 128}, {1, 1, 128}, {1, 16, 128}}},  // Different seq length
        2,                                                           // topk
        4,                                                           // number_of_experts
        256                                                          // intermediate_size
    },
    {
        // large hidden
        {{-1, -1, 2048}, {{1, 4, 2048}, {1, 1, 2048}}},  // prefill + decode
        4,                                               // topk
        8,                                               // number_of_experts
        512                                              // intermediate_size
    },
};

// Uncompressed experts use raw f16 weights with no dequantization scaling, so the
// gate/up/down accumulations overflow f16 unless hidden/intermediate are kept small.
const std::vector<MoeTestShapeParams> moe_params_smoke_uncompressed = {
    {
        {{-1, -1, 64}, {{1, 8, 64}, {1, 1, 64}, {1, 4, 64}}},  // seq_len=dynamic, hidden_size=64
        2,                                                     // topk
        4,                                                     // number_of_experts
        64                                                     // intermediate_size
    },
};

// Compressed weights — full GatherMatmul → MOECompressed → FuseMoERouter pipeline.
const std::vector<ov::element::Type> weights_precisions = {
    ov::element::u8,
    ov::element::u4,
};

// gate_idx values: 0 = real gpt-oss layout (gate at even), 1 = inverted layout.
const std::vector<size_t> gate_idx_values = {0, 1};

INSTANTIATE_TEST_SUITE_P(smoke_MoE3GemmCompressedFusion,
                         MoECompressedFusionTest,
                         ::testing::Combine(::testing::ValuesIn(moe_params_smoke),
                                            ::testing::Values(MoePatternType::GEMM3),
                                            ::testing::ValuesIn(routing_types),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::Values(ov::element::f16),  // decompression_precision
                                            ::testing::Values(ov::element::f16),  // scale_precision
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(ov::test::utils::DecompressionType::full,
                                                              ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(true),  // reshape_on_decompression
                                            ::testing::Values(128),
                                            ::testing::Values(size_t{0}),  // gate_idx unused for GEMM3
                                            ::testing::Values(false),      // force_gather_matmul
                                            ::testing::Values(MoEActivationType::SWISH),
                                            ::testing::Values(false),   // use_per_expert_scale
                                            ::testing::Values(false),   // use_layernorm_multiply
                                            ::testing::Values(true)),   // use_weight_decompression
                         MoECompressedFusionTest::getTestCaseName);

// hidden_size 256 is too short for the u3 batched GEMV, so decode falls back to the grouped GEMM there;
// hidden_size 2048 runs the batched GEMV for decode (up to GPU_MOE_BATCHED_GEMV_THRESHOLD tokens, by default 2 to 16
// depending on the GPU).
// Scalar zp is the NNCF int3 layout (symmetric u3 with zp = 4 for all experts).
const std::vector<MoeTestShapeParams> moe_params_smoke_u3 = {
    {
        {{-1, -1, 256}, {{1, 40, 256}, {1, 1, 256}, {1, 3, 256}, {1, 40, 256}}},  // prefill > gemv threshold + decode
        4,                                                                        // topk
        8,                                                                        // number_of_experts
        512                                                                       // intermediate_size
    },
    {
        {{-1, -1, 2048}, {{1, 40, 2048}, {1, 1, 2048}, {1, 4, 2048}}},  // prefill + decode
        4,                                                              // topk
        8,                                                              // number_of_experts
        512                                                             // intermediate_size
    },
};

INSTANTIATE_TEST_SUITE_P(smoke_MoE3GemmCompressedFusion_u3,
                         MoECompressedFusionTest,
                         ::testing::Combine(::testing::ValuesIn(moe_params_smoke_u3),
                                            ::testing::Values(MoePatternType::GEMM3),
                                            ::testing::ValuesIn(routing_types),
                                            ::testing::Values(ov::element::u3),
                                            ::testing::Values(ov::element::f16),  // decompression_precision
                                            ::testing::Values(ov::element::f16),  // scale_precision
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(ov::test::utils::DecompressionType::full,
                                                              ov::test::utils::DecompressionType::scalar,
                                                              ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(true),  // reshape_on_decompression
                                            ::testing::Values(128),
                                            ::testing::Values(size_t{0}),  // gate_idx unused for GEMM3
                                            ::testing::Values(false),      // force_gather_matmul
                                            ::testing::Values(MoEActivationType::SWISH),
                                            ::testing::Values(false),  // use_per_expert_scale
                                            ::testing::Values(false),  // use_layernorm_multiply
                                            ::testing::Values(true)),  // use_weight_decompression
                         MoECompressedFusionTest::getTestCaseName);

// GPT-OSS 2-GEMM pattern (combined gate/up MatMul + Slice/Clamp/Add/Swish).
// gate_idx=0 matches real gpt-oss IR; gate_idx=1 covers the inverted layout.
INSTANTIATE_TEST_SUITE_P(smoke_MoE2GemmCompressedFusion,
                         MoECompressedFusionTest,
                         ::testing::Combine(::testing::ValuesIn(moe_params_smoke),
                                            ::testing::Values(MoePatternType::GEMM2),
                                            ::testing::Values(MoERoutingType::SOFTMAX),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::Values(ov::element::f16),  // decompression_precision
                                            ::testing::Values(ov::element::f16),  // scale_precision
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(true),  // reshape_on_decompression
                                            ::testing::Values(128),
                                            ::testing::ValuesIn(gate_idx_values),
                                            ::testing::Values(false),  // force_gather_matmul
                                            ::testing::Values(MoEActivationType::SWISH),
                                            ::testing::Values(false),   // use_per_expert_scale
                                            ::testing::Values(false),   // use_layernorm_multiply
                                            ::testing::Values(true)),   // use_weight_decompression
                         MoECompressedFusionTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MoEGatherMatmul,
                         MoECompressedFusionTest,
                         ::testing::Combine(::testing::ValuesIn(moe_params_smoke),
                                            ::testing::Values(MoePatternType::GEMM3),
                                            ::testing::ValuesIn(routing_types),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::Values(ov::element::f16),  // decompression_precision
                                            ::testing::Values(ov::element::f16),  // scale_precision
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(true),  // reshape_on_decompression
                                            ::testing::Values(128),
                                            ::testing::Values(size_t{0}),  // gate_idx unused for GEMM3
                                            ::testing::Values(true),       // force_gather_matmul
                                            ::testing::Values(MoEActivationType::SWISH),
                                            ::testing::Values(false),   // use_per_expert_scale
                                            ::testing::Values(false),   // use_layernorm_multiply
                                            ::testing::Values(true)),   // use_weight_decompression
                         MoECompressedFusionTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MoEGatherMatmulSymmetricI8,
                         MoECompressedFusionTest,
                         ::testing::Combine(::testing::Values(MoeTestShapeParams{{{-1, -1, 128}, {{1, 1, 128}, {1, 8, 128}, {1, 24, 128}}},
                                                                                2,
                                                                                4,
                                                                                256}),
                                            ::testing::Values(MoePatternType::GEMM3),
                                            ::testing::Values(MoERoutingType::SOFTMAX),
                                            ::testing::Values(ov::element::i8),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::element::f16),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(ov::test::utils::DecompressionType::empty),
                                            ::testing::Values(true),
                                            ::testing::Values(16, 32),
                                            ::testing::Values(size_t{0}),
                                            ::testing::Values(true),
                                            ::testing::Values(MoEActivationType::SWISH),
                                            ::testing::Values(false),
                                            ::testing::Values(false),
                                            ::testing::Values(true)),
                         MoECompressedFusionTest::getTestCaseName);

// 2-GEMM unfused: covers GatherMatmul OCL clamp/bias/swiglu compile path.
INSTANTIATE_TEST_SUITE_P(smoke_MoE2GemmGatherMatmul,
                         MoECompressedFusionTest,
                         ::testing::Combine(::testing::ValuesIn(moe_params_smoke),
                                            ::testing::Values(MoePatternType::GEMM2),
                                            ::testing::Values(MoERoutingType::SOFTMAX),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::Values(ov::element::f16),  // decompression_precision
                                            ::testing::Values(ov::element::f16),  // scale_precision
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(true),  // reshape_on_decompression
                                            ::testing::Values(128),
                                            ::testing::ValuesIn(gate_idx_values),
                                            ::testing::Values(true),  // force_gather_matmul
                                            ::testing::Values(MoEActivationType::SWISH),
                                            ::testing::Values(false),   // use_per_expert_scale
                                            ::testing::Values(false),   // use_layernorm_multiply
                                            ::testing::Values(true)),   // use_weight_decompression
                         MoECompressedFusionTest::getTestCaseName);

const auto moe_precision_test_params = ::testing::Combine(::testing::Values(moe_params_smoke[1]),
                                                          ::testing::Values(MoePatternType::GEMM3, MoePatternType::GEMM2),
                                                          ::testing::Values(MoERoutingType::SOFTMAX),
                                                          ::testing::Values(ov::element::u4),   // weights_precision
                                                          ::testing::Values(ov::element::f16),  // decompression_precision
                                                          ::testing::Values(ov::element::f16),  // scale_precision
                                                          ::testing::Values(ov::test::utils::DecompressionType::full),
                                                          ::testing::Values(ov::test::utils::DecompressionType::full),
                                                          ::testing::Values(true),  // reshape_on_decompression
                                                          ::testing::Values(128),
                                                          ::testing::Values(size_t{0}),   // gate_idx
                                                          ::testing::Values(true, false),  // force_gather_matmul
                                                          ::testing::Values(MoEActivationType::SWISH),
                                                          ::testing::Values(false),   // use_per_expert_scale
                                                          ::testing::Values(false),   // use_layernorm_multiply
                                                          ::testing::Values(true));  // use_weight_decompression

INSTANTIATE_TEST_SUITE_P(smoke_MoECompressedF32,
                         MoECompressedF32Test,
                         moe_precision_test_params,
                         MoECompressedF32Test::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MoECompressedDynamicPrecisionF32Model,
                         MoECompressedDynamicPrecisionF32ModelTest,
                         moe_precision_test_params,
                         MoECompressedDynamicPrecisionF32ModelTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MoECompressedDynamicPrecisionF16Model,
                         MoECompressedDynamicPrecisionF16ModelTest,
                         moe_precision_test_params,
                         MoECompressedDynamicPrecisionF16ModelTest::getTestCaseName);

// Gemma-4 style: Gelu activation + SOFTMAX routing with a per-expert scale table (Const[N] → Gather(topk_idx) → Multiply).
INSTANTIATE_TEST_SUITE_P(smoke_MoE3GemmGeluCompressed,
                         MoECompressedFusionTest,
                         ::testing::Combine(::testing::ValuesIn(moe_params_smoke),
                                            ::testing::Values(MoePatternType::GEMM3),
                                            ::testing::Values(MoERoutingType::SOFTMAX),
                                            ::testing::Values(ov::element::u4),   // weights_precision
                                            ::testing::Values(ov::element::f16),  // decompression_precision
                                            ::testing::Values(ov::element::f16),  // scale_precision
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(true),  // reshape_on_decompression
                                            ::testing::Values(128),
                                            ::testing::Values(size_t{0}),  // gate_idx unused for GEMM3
                                            ::testing::Values(false),      // force_gather_matmul
                                            ::testing::Values(MoEActivationType::GELU, MoEActivationType::GELU_ERF),
                                            ::testing::Values(true, false),  // use_per_expert_scale
                                            ::testing::Values(true, false),  // use_layernorm_multiply
                                            ::testing::Values(true)),        // use_weight_decompression
                         MoECompressedFusionTest::getTestCaseName);

// Gelu gate on u3: applied by the batched GEMV (decode) and by the epilogue of the int8 gate GEMM (prefill).
INSTANTIATE_TEST_SUITE_P(smoke_MoE3GemmGeluCompressed_u3,
                         MoECompressedFusionTest,
                         ::testing::Combine(::testing::ValuesIn(moe_params_smoke_u3),
                                            ::testing::Values(MoePatternType::GEMM3),
                                            ::testing::Values(MoERoutingType::SOFTMAX),
                                            ::testing::Values(ov::element::u3),   // weights_precision
                                            ::testing::Values(ov::element::f16),  // decompression_precision
                                            ::testing::Values(ov::element::f16),  // scale_precision
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(ov::test::utils::DecompressionType::full,
                                                              ov::test::utils::DecompressionType::scalar),
                                            ::testing::Values(true),  // reshape_on_decompression
                                            ::testing::Values(128),
                                            ::testing::Values(size_t{0}),  // gate_idx unused for GEMM3
                                            ::testing::Values(false),      // force_gather_matmul
                                            ::testing::Values(MoEActivationType::GELU, MoEActivationType::GELU_ERF),
                                            ::testing::Values(false),  // use_per_expert_scale
                                            ::testing::Values(false),  // use_layernorm_multiply
                                            ::testing::Values(true)),  // use_weight_decompression
                         MoECompressedFusionTest::getTestCaseName);

// Uncompressed (FP16) experts: dense Tile/MatMul ops run natively
// (would otherwise fail with "MOE ... is not supported").
INSTANTIATE_TEST_SUITE_P(smoke_MoE3GemmUncompressed,
                         MoECompressedFusionTest,
                         ::testing::Combine(::testing::ValuesIn(moe_params_smoke_uncompressed),
                                            ::testing::Values(MoePatternType::GEMM3),
                                            ::testing::ValuesIn(routing_types),
                                            ::testing::Values(ov::element::f16),  // weights_precision (uncompressed)
                                            ::testing::Values(ov::element::f16),  // decompression_precision
                                            ::testing::Values(ov::element::f16),  // scale_precision
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(true),  // reshape_on_decompression
                                            ::testing::Values(128),
                                            ::testing::Values(size_t{0}),  // gate_idx unused for GEMM3
                                            ::testing::Values(false),      // force_gather_matmul
                                            ::testing::Values(MoEActivationType::SWISH),
                                            ::testing::Values(false),   // use_per_expert_scale
                                            ::testing::Values(false),   // use_layernorm_multiply
                                            ::testing::Values(false)),  // use_weight_decompression
                         MoECompressedFusionTest::getTestCaseName);

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    ::setenv(name, value, 1);
#endif
}

void unset_env_var(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    ::unsetenv(name);
#endif
}

// GGUF Q4_1/Q4_K store integer zero points as u8 next to u4 weights; kernels must not assume packed u4 zero points.
// opt_in_prefill selects the non-default prefill kernels: fused MoE micro-GEMM (Xe2+) or GatherMatmul oneDNN grouped matmul.
class MoECompressedZeroPointTest : public MoECompressedFusionTest {
protected:
    MoECompressedZeroPointTest(ov::element::Type zero_point_type, bool opt_in_prefill) : zero_point_type(zero_point_type), opt_in_prefill(opt_in_prefill) {}

    void SetUp() override {
        MoECompressedFusionTest::SetUp();
        if (IsSkipped() || HasFailure()) {
            return;
        }
        if (opt_in_prefill) {
            const bool force_gather_matmul = std::get<11>(GetParam());
            prefill_env_var = force_gather_matmul ? "GATHER_MATMUL_USE_ONEDNN_PREFILL" : "OV_GPU_MOE_USE_GROUPED_GEMM_PREFILL";
            set_env_var(prefill_env_var, force_gather_matmul ? "1" : "0");
        }
        if (zero_point_type != ov::element::u8) {
            return;
        }
        size_t widened_zero_points = 0;
        for (const auto& op : function->get_ordered_ops()) {
            if (!ov::is_type<ov::op::v1::Subtract>(op)) {
                continue;
            }
            auto zp_node = op->get_input_node_shared_ptr(1);
            while (ov::is_type<ov::op::v1::Reshape>(zp_node) || ov::is_type<ov::op::v0::Convert>(zp_node)) {
                zp_node = zp_node->get_input_node_shared_ptr(0);
            }
            const auto zp = ov::as_type_ptr<ov::op::v0::Constant>(zp_node);
            if (zp && zp->get_element_type() == ov::element::u4) {
                ov::replace_node(zp, std::make_shared<ov::op::v0::Constant>(ov::element::u8, zp->get_shape(), zp->cast_vector<uint8_t>()));
                ++widened_zero_points;
            }
        }
        ASSERT_GT(widened_zero_points, 0u) << "No u4 zero point found to convert to u8";
    }

    void TearDown() override {
        MoECompressedFusionTest::TearDown();
        if (prefill_env_var) {
            unset_env_var(prefill_env_var);
        }
    }

private:
    ov::element::Type zero_point_type;
    bool opt_in_prefill;
    const char* prefill_env_var = nullptr;
};

class MoECompressedU8ZeroPointTest : public MoECompressedZeroPointTest {
public:
    MoECompressedU8ZeroPointTest() : MoECompressedZeroPointTest(ov::element::u8, false) {}
};

class MoECompressedU4ZeroPointOptInPrefillTest : public MoECompressedZeroPointTest {
public:
    MoECompressedU4ZeroPointOptInPrefillTest() : MoECompressedZeroPointTest(ov::element::u4, true) {}
};

class MoECompressedU8ZeroPointOptInPrefillTest : public MoECompressedZeroPointTest {
public:
    MoECompressedU8ZeroPointOptInPrefillTest() : MoECompressedZeroPointTest(ov::element::u8, true) {}
};

TEST_P(MoECompressedU8ZeroPointTest, Inference) {
    run();
}

TEST_P(MoECompressedU4ZeroPointOptInPrefillTest, Inference) {
    run();
}

TEST_P(MoECompressedU8ZeroPointOptInPrefillTest, Inference) {
    run();
}

// Token counts cover the fused batched GEMV and the GatherMatmul single-token, multi-token and batched kernels.
INSTANTIATE_TEST_SUITE_P(smoke_MoECompressedU8ZeroPoint,
                         MoECompressedU8ZeroPointTest,
                         ::testing::Combine(::testing::ValuesIn(moe_params_smoke),
                                            ::testing::Values(MoePatternType::GEMM3, MoePatternType::GEMM2),
                                            ::testing::Values(MoERoutingType::SOFTMAX),
                                            ::testing::Values(ov::element::u4),   // weights_precision
                                            ::testing::Values(ov::element::f16),  // decompression_precision
                                            ::testing::Values(ov::element::f16),  // scale_precision
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(ov::test::utils::DecompressionType::full),
                                            ::testing::Values(true),  // reshape_on_decompression
                                            ::testing::Values(128),
                                            ::testing::Values(size_t{0}),    // gate_idx
                                            ::testing::Values(false, true),  // force_gather_matmul
                                            ::testing::Values(MoEActivationType::SWISH),
                                            ::testing::Values(false),  // use_per_expert_scale
                                            ::testing::Values(false),  // use_layernorm_multiply
                                            ::testing::Values(true)),  // use_weight_decompression
                         MoECompressedU8ZeroPointTest::getTestCaseName);

// Prefill above the fused batched GEMV (32 tokens) and the GatherMatmul batched kernel (16 tokens) thresholds.
const std::vector<MoeTestShapeParams> moe_params_prefill = {
    {
        {{-1, -1, 256}, {{1, 40, 256}, {1, 64, 256}, {1, 1, 256}}},  // prefill + decode
        4,                                                           // topk
        8,                                                           // number_of_experts
        512                                                          // intermediate_size
    },
};

const auto moe_zero_point_prefill_params = ::testing::Combine(::testing::ValuesIn(moe_params_prefill),
                                                              ::testing::Values(MoePatternType::GEMM3),
                                                              ::testing::Values(MoERoutingType::SOFTMAX),
                                                              ::testing::Values(ov::element::u4),   // weights_precision
                                                              ::testing::Values(ov::element::f16),  // decompression_precision
                                                              ::testing::Values(ov::element::f16),  // scale_precision
                                                              ::testing::Values(ov::test::utils::DecompressionType::full),
                                                              ::testing::Values(ov::test::utils::DecompressionType::full),
                                                              ::testing::Values(true),  // reshape_on_decompression
                                                              ::testing::Values(128),
                                                              ::testing::Values(size_t{0}),    // gate_idx unused for GEMM3
                                                              ::testing::Values(false, true),  // force_gather_matmul
                                                              ::testing::Values(MoEActivationType::SWISH),
                                                              ::testing::Values(false),  // use_per_expert_scale
                                                              ::testing::Values(false),  // use_layernorm_multiply
                                                              ::testing::Values(true));  // use_weight_decompression

INSTANTIATE_TEST_SUITE_P(smoke_MoECompressedU8ZeroPointPrefill,
                         MoECompressedU8ZeroPointTest,
                         moe_zero_point_prefill_params,
                         MoECompressedU8ZeroPointTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MoECompressedU4ZeroPointOptInPrefill,
                         MoECompressedU4ZeroPointOptInPrefillTest,
                         moe_zero_point_prefill_params,
                         MoECompressedU4ZeroPointOptInPrefillTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_MoECompressedU8ZeroPointOptInPrefill,
                         MoECompressedU8ZeroPointOptInPrefillTest,
                         moe_zero_point_prefill_params,
                         MoECompressedU8ZeroPointOptInPrefillTest::getTestCaseName);

}  // namespace
