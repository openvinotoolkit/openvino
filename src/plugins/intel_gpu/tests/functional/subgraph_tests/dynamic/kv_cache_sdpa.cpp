// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "common_test_utils/subgraph_builders/llm_builders.hpp"
#include "functional_test_utils/skip_tests_config.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "shared_test_classes/base/utils/compare_results.hpp"
#include "subgraphs_builders.hpp"
#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"

namespace {
using ov::test::InputShape;

struct Params {
    bool with_rearrange;
    bool with_mask;
    bool with_scale;
    bool causal;
    bool compressed;
    size_t batch;
    ov::element::Type model_element_type;
    size_t num_iter;
    size_t num_groups;
    size_t k_head_size;
    size_t v_head_size;
    int32_t initial_batch;
    std::vector<int64_t> qkv_order;
    size_t context_size = 7;
    bool boolean_mask = false;
};

class SDPAWithKVCacheTest : public ::testing::Test, public ::testing::WithParamInterface<Params> {
public:
    void test_smoke_multiple_iterations_stateful(const Params& p) {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();
#if defined(ANDROID)
        GTEST_SKIP();
#endif
        // SDPA_SKIP_REF_CHECK: skip the CPU reference compute + accuracy compare (expensive at large
        // context_size). The GPU keeps its own KV state and never consumes the reference caches. Off by default.
        const bool skip_ref_check = std::getenv("SDPA_SKIP_REF_CHECK") != nullptr;
        auto core = ov::test::utils::PluginCache::get().core();

        if (p.model_element_type == ov::element::bf16) {
            const auto capabilities = core->get_property(ov::test::utils::DEVICE_GPU, ov::device::capabilities);
            if (std::find(capabilities.cbegin(), capabilities.cend(), ov::intel_gpu::capability::HW_MATMUL) == capabilities.cend())
                GTEST_SKIP();
        }

        ov::AnyMap properties = {ov::hint::inference_precision(p.model_element_type),
                                 ov::intel_gpu::hint::enable_sdpa_optimization(true)};

        if (p.compressed) {
            properties.emplace(ov::hint::kv_cache_precision(ov::element::i8));
        } else {
            properties.emplace(ov::hint::kv_cache_precision(p.model_element_type));
        }

        const size_t n_heads = 16;
        const size_t k_features = p.k_head_size;
        const size_t v_features = p.v_head_size;
        const size_t context_size = p.context_size;

        const std::vector<int64_t>& qkv_order = p.qkv_order;

        ov::element::Type element_type = p.model_element_type;

        const bool stateful = true;
        const bool causal = p.causal;
        const bool with_mask = p.with_mask;
        const bool with_scale = p.with_scale;
        const bool compressed = p.compressed;
        const bool boolean_mask = p.boolean_mask;

        auto model = ov::test::utils::make_llm_kv_cache_sdpa_pattern(ov::Dimension::dynamic(),
                                                                     n_heads,
                                                                     k_features,
                                                                     v_features,
                                                                     element_type,
                                                                     qkv_order,
                                                                     causal,
                                                                     with_mask,
                                                                     with_scale,
                                                                     stateful,
                                                                     p.with_rearrange,
                                                                     p.num_groups,
                                                                     boolean_mask);
        auto ref_model = ov::test::utils::make_llm_kv_cache_sdpa_pattern(ov::Dimension::dynamic(),
                                                                         n_heads,
                                                                         k_features,
                                                                         v_features,
                                                                         element_type,
                                                                         qkv_order,
                                                                         causal,
                                                                         with_mask,
                                                                         with_scale,
                                                                         !stateful,
                                                                         p.with_rearrange,
                                                                         p.num_groups,
                                                                         boolean_mask);

        ov::pass::Manager manager;
        manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
        manager.run_passes(ref_model);

        auto compiled_model = core->compile_model(model, ov::test::utils::DEVICE_GPU, properties);

        if (p.boolean_mask) {
            // A decomposed SDPA shows up as Gemm + SoftMax.
            const auto runtime_model = compiled_model.get_runtime_model();
            std::vector<std::string> layer_types;
            for (const auto& op : runtime_model->get_ordered_ops()) {
                const auto& rt_info = op->get_rt_info();
                auto it = rt_info.find(ov::exec_model_info::LAYER_TYPE);
                if (it != rt_info.end())
                    layer_types.push_back(it->second.as<std::string>());
            }
            ov::test::CheckNumberOfNodesWithTypes(runtime_model, {"Gemm", "SoftMax"}, 0);
            const auto fused = std::count_if(layer_types.cbegin(), layer_types.cend(), [](const std::string& t) {
                return t.find("scaled_dot_product_attention") != std::string::npos;
            });
            ASSERT_EQ(1u, fused) << ov::test::utils::vec2str(layer_types);
        }

        auto in_q = model->get_parameters().at(0);
        auto in_k_new_token = model->get_parameters().at(1);
        auto in_v_new_token = model->get_parameters().at(2);
        auto in_beam_idx = p.with_rearrange ? model->get_parameters().at(3) : nullptr;

        auto output = model->get_results().at(0);

        auto beam_idx_shape = ov::Shape{p.batch};

        auto adjust_qkv_shape = [&qkv_order](ov::Shape shape) {
            ov::Shape res(shape.size(), 0);
            for (size_t i = 0; i < shape.size(); i++) {
                res[qkv_order[i]] = shape[i];
            }

            return res;
        };

        auto get_ref_results = [&ref_model, &p](const ov::Tensor& k_cache,
                                                const ov::Tensor& v_cache,
                                                const ov::Tensor& k_new_token_data,
                                                const ov::Tensor& v_new_token_data,
                                                const ov::Tensor& q_data,
                                                const ov::Tensor& beam_idx_data,
                                                const ov::Shape& beam_idx_shape) {
            auto q = ref_model->get_parameters().at(0);
            auto k_past = ref_model->get_parameters().at(1);
            auto v_past = ref_model->get_parameters().at(2);
            auto k_new_token = ref_model->get_parameters().at(3);
            auto v_new_token = ref_model->get_parameters().at(4);
            auto beam_idx = p.with_rearrange ? ref_model->get_parameters().at(5) : nullptr;
            std::map<ov::Output<ov::Node>, ov::PartialShape> input_shapes = {
                {q, q_data.get_shape()},
                {k_past, k_cache.get_shape()},
                {v_past, v_cache.get_shape()},
                {k_new_token, k_new_token_data.get_shape()},
                {v_new_token, v_new_token_data.get_shape()},
            };
            std::map<std::shared_ptr<ov::Node>, ov::Tensor> inputs = {
                {q, q_data},
                {k_past, k_cache},
                {v_past, v_cache},
                {k_new_token, k_new_token_data},
                {v_new_token, v_new_token_data},
            };
            if (p.with_rearrange) {
                input_shapes[beam_idx] = beam_idx_shape;
                inputs.emplace(beam_idx, beam_idx_data);
            }
            ref_model->reshape(input_shapes);
            return ov::test::utils::infer_on_template(ref_model, inputs);
        };

        ov::element::Type inference_precision =
            core->get_property(ov::test::utils::DEVICE_GPU, ov::hint::inference_precision);
        auto compare_tensors = [&model, &inference_precision](const std::vector<ov::Tensor> expected,
                                                              const std::vector<ov::Tensor>& actual) {
            ASSERT_EQ(expected.size(), actual.size());
            const auto& compareMap = ov::test::utils::getCompareMap();
            for (size_t i = 0; i < expected.size(); i++) {
                auto it = compareMap.find(ov::op::v13::ScaledDotProductAttention::get_type_info_static());
                ASSERT_NE(it, compareMap.end());
                it->second(model->get_result(),
                           i,
                           inference_precision,
                           expected[i],
                           actual[i],
                           1e-1f,
                           1e-1f,
                           0.1f,
                           1.f);
            }
        };

        auto infer_request = compiled_model.create_infer_request();

        auto sdpa_out = infer_request.get_tensor(output);
        auto tensor_q = infer_request.get_tensor(in_q);
        auto tensor_k_new_token = infer_request.get_tensor(in_k_new_token);
        auto tensor_v_new_token = infer_request.get_tensor(in_v_new_token);

        auto generator = ov::test::utils::InputGenerateData(-0.5, 1, 30000, 1);

        for (size_t num_repeats = 0; num_repeats < 2; num_repeats++) {
            ov::Tensor ref_k_cache;
            ov::Tensor ref_v_cache;
            size_t cache_size = 0;
            {
                // first infer
                size_t init_batch = p.initial_batch == -1 ? p.batch : static_cast<size_t>(p.initial_batch);
                const ov::Shape new_k_token_size_initial =
                    adjust_qkv_shape({init_batch, n_heads / p.num_groups, context_size, k_features});
                const ov::Shape new_v_token_size_initial =
                    adjust_qkv_shape({init_batch, n_heads / p.num_groups, context_size, v_features});
                const ov::Shape k_cache_size_initial =
                    adjust_qkv_shape({init_batch, n_heads / p.num_groups, cache_size, k_features});
                const ov::Shape v_cache_size_initial =
                    adjust_qkv_shape({init_batch, n_heads / p.num_groups, cache_size, v_features});
                const ov::Shape q_in_size_initial = adjust_qkv_shape({init_batch, n_heads, context_size, k_features});

                auto k_new_token_data =
                    ov::test::utils::create_and_fill_tensor(element_type, new_k_token_size_initial, generator);
                auto v_new_token_data =
                    ov::test::utils::create_and_fill_tensor(element_type, new_v_token_size_initial, generator);
                auto q_data = ov::test::utils::create_and_fill_tensor(element_type, q_in_size_initial, generator);

                tensor_q.set_shape(q_data.get_shape());
                tensor_k_new_token.set_shape(k_new_token_data.get_shape());
                tensor_v_new_token.set_shape(v_new_token_data.get_shape());

                q_data.copy_to(tensor_q);
                k_new_token_data.copy_to(tensor_k_new_token);
                v_new_token_data.copy_to(tensor_v_new_token);

                auto init_beam_idx_shape = ov::Shape{init_batch};
                auto init_beam_idx_data_0 = ov::Tensor(ov::element::i32, init_beam_idx_shape);
                for (size_t i = 0; i < init_batch; i++) {
                    init_beam_idx_data_0.data<int32_t>()[i] = 0;
                }

                if (p.with_rearrange) {
                    infer_request.set_tensor(in_beam_idx, init_beam_idx_data_0);
                }

                ref_k_cache = ov::Tensor(element_type, k_cache_size_initial);
                ref_v_cache = ov::Tensor(element_type, v_cache_size_initial);

                if (!skip_ref_check) {
                    auto ref_results = get_ref_results(ref_k_cache,
                                                       ref_v_cache,
                                                       k_new_token_data,
                                                       v_new_token_data,
                                                       q_data,
                                                       init_beam_idx_data_0,
                                                       init_beam_idx_shape);
                    ref_k_cache = ref_results[1];
                    ref_v_cache = ref_results[2];

                    infer_request.infer();

                    compare_tensors({ref_results[0]}, {sdpa_out});
                } else {
                    infer_request.infer();
                }

                cache_size += context_size;
            }

            auto beam_idx_data_0 = ov::Tensor(ov::element::i32, beam_idx_shape);
            auto beam_idx_data_1 = ov::Tensor(ov::element::i32, beam_idx_shape);
            auto beam_idx_data_2 = ov::Tensor(ov::element::i32, beam_idx_shape);
            auto beam_idx_data_init = ov::Tensor(ov::element::i32, beam_idx_shape);
            for (size_t i = 0; i < p.batch; i++) {
                beam_idx_data_0.data<int32_t>()[i] = i;
                beam_idx_data_1.data<int32_t>()[i] = p.batch - i - 1;
                beam_idx_data_2.data<int32_t>()[i] = 0;
            }

            std::vector<ov::Tensor> beam_idx_data_array = {
                beam_idx_data_0,
                beam_idx_data_1,
                beam_idx_data_2,
            };

            const size_t input_tokens = 1;
            const ov::Shape new_k_token_size =
                adjust_qkv_shape({p.batch, n_heads / p.num_groups, input_tokens, k_features});
            const ov::Shape new_v_token_size =
                adjust_qkv_shape({p.batch, n_heads / p.num_groups, input_tokens, v_features});
            size_t context_length = cache_size + input_tokens;
            for (size_t i = 0; i < p.num_iter; i++, context_length += input_tokens) {
                ov::Shape q_in_size_loop = adjust_qkv_shape({p.batch, n_heads, input_tokens, k_features});
                auto k_new_token_data =
                    ov::test::utils::create_and_fill_tensor(element_type, new_k_token_size, generator);
                auto v_new_token_data =
                    ov::test::utils::create_and_fill_tensor(element_type, new_v_token_size, generator);
                auto q_data = ov::test::utils::create_and_fill_tensor(element_type, q_in_size_loop, generator);
                size_t beam_idx_array_idx = i == 0 ? 2 : i % 2;
                if (p.with_rearrange) {
                    infer_request.set_tensor(in_beam_idx, beam_idx_data_array[beam_idx_array_idx]);
                }

                ov::TensorVector ref_results;
                if (!skip_ref_check) {
                    ref_results = get_ref_results(ref_k_cache,
                                                  ref_v_cache,
                                                  k_new_token_data,
                                                  v_new_token_data,
                                                  q_data,
                                                  beam_idx_data_array[beam_idx_array_idx],
                                                  beam_idx_shape);

                    ref_k_cache = ref_results[1];
                    ref_v_cache = ref_results[2];
                }

                tensor_q.set_shape(q_data.get_shape());
                tensor_k_new_token.set_shape(k_new_token_data.get_shape());
                tensor_v_new_token.set_shape(v_new_token_data.get_shape());

                q_data.copy_to(tensor_q);
                k_new_token_data.copy_to(tensor_k_new_token);
                v_new_token_data.copy_to(tensor_v_new_token);

                infer_request.infer();

                if (!skip_ref_check) {
                    compare_tensors({ref_results[0]}, {sdpa_out});
                }
            }

            if (!compressed && !skip_ref_check) {
                auto variables = infer_request.query_state();
                for (auto& variable : variables) {
                    auto state = variable.get_state();
                    ASSERT_EQ(state.get_element_type(), element_type);
                    if (state.get_shape()[3] == k_features)
                        compare_tensors({ref_k_cache}, {state});
                    if (state.get_shape()[3] == v_features)
                        compare_tensors({ref_v_cache}, {state});
                }
            }

            infer_request.reset_state();
        }
    }

    static std::string get_test_case_name(::testing::TestParamInfo<Params> obj) {
        Params p = obj.param;

        std::ostringstream result;
        result << "with_rearrange=" << p.with_rearrange << "_";
        result << "batch=" << p.batch << "_";
        result << "et=" << p.model_element_type << "_";
        result << "num_iter=" << p.num_iter << "_";
        result << "num_groups=" << p.num_groups << "_";
        result << "initial_batch=" << p.initial_batch << "_";
        result << "qkv_order=" << ov::test::utils::vec2str(p.qkv_order) << "_";
        result << "mask=" << p.with_mask << "_";
        result << "scale=" << p.with_scale << "_";
        result << "causal=" << p.causal << "_";
        result << "compressed=" << p.compressed << "";
        result << "k_head=" << p.k_head_size << "";
        result << "v_head=" << p.v_head_size << "";
        if (p.boolean_mask)
            result << "_bool_mask=1";
        return result.str();
    }
};

TEST_P(SDPAWithKVCacheTest, MultipleIterationStateful) {
    test_smoke_multiple_iterations_stateful(GetParam());
}

std::vector<Params> get_test_params() {
    std::vector<Params> p;
    const bool with_rearrange = true;
    const bool with_mask = true;
    const bool with_scale = true;
    const bool causal = true;
    const bool compressed = true;

    p.push_back({with_rearrange, !with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::f16, 10, 1, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});
    p.push_back({!with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});
    p.push_back({!with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {1, 2, 0, 3}});

    // Multi heads
    p.push_back({with_rearrange, !with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::f16, 10, 1, 128, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::f16, 10, 4, 128, 96, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::f16, 5, 1, 96, 128, 1, {0, 2, 1, 3}});
    p.push_back({!with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::f16, 10, 4, 128, 96, 1, {0, 2, 1, 3}});
    p.push_back({!with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::f16, 19, 4, 192, 64, 1, {1, 2, 0, 3}});

    // Beam search
    p.push_back({with_rearrange, !with_mask, !with_scale, !causal, !compressed, 2, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, !with_mask, !with_scale, !causal, !compressed, 4, ov::element::Type_t::f16, 5, 16, 64, 64, 1, {0, 2, 1, 3}});

    p.push_back({with_rearrange, !with_mask, !with_scale, !causal, !compressed, 2, ov::element::Type_t::f16, 10, 4, 128, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, !with_mask, !with_scale, !causal, !compressed, 4, ov::element::Type_t::f16, 5, 16, 192, 96, 1, {0, 2, 1, 3}});

    // Compressed
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 1, ov::element::Type_t::f16, 10, 1, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 1, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 1, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 1, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {1, 2, 0, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 1, ov::element::Type_t::f16, 10, 4, 128, 96, 1, {1, 2, 0, 3}});

    // Large prefill (k/v_head_size=128, q=context_size=4096). SDPA_SKIP_REF_CHECK=1 skips the expensive CPU reference compare.
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 1, ov::element::Type_t::f16, 1, 1, 128, 128, 1, {0, 1, 2, 3}, 128});

    // Compressed beam search (batch > 1 exercises indirect sdpa_opt path on IMMAD)
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 2, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});

    // Compressed, one-token first infer (KV length 1, e.g. Whisper's language detection): the per-token scales and zero
    // points that non-IMMAD devices store interleaved are [B, H, 1, 2] there, which must not be taken for per-channel ones.
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 1, ov::element::Type_t::f16, 3, 1, 64, 64, 1, {0, 1, 2, 3}, 1});
    p.push_back({with_rearrange, !with_mask, !with_scale, causal, compressed, 1, ov::element::Type_t::f16, 3, 4, 64, 64, 1, {0, 2, 1, 3}, 1});

    /* -- causal mask -- */

    p.push_back({with_rearrange, !with_mask, !with_scale, causal, !compressed, 1, ov::element::Type_t::f16, 10, 1, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, !compressed, 1, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, !compressed, 1, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});
    p.push_back({!with_rearrange, with_mask, !with_scale, causal, !compressed, 1, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, !compressed, 1, ov::element::Type_t::f16, 10, 4, 128, 64, 1, {0, 2, 1, 3}});
    p.push_back({!with_rearrange, with_mask, !with_scale, causal, !compressed, 1, ov::element::Type_t::f16, 5, 4, 64, 96, 1, {0, 1, 2, 3}});

    // Beam search
    p.push_back({with_rearrange, !with_mask, !with_scale, causal, !compressed, 2, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, !with_mask, !with_scale, causal, !compressed, 4, ov::element::Type_t::f16, 5, 16, 64, 64, 1, {0, 2, 1, 3}});
    p.push_back({with_rearrange, !with_mask, !with_scale, causal, !compressed, 2, ov::element::Type_t::f16, 10, 4, 96, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, !with_mask, !with_scale, causal, !compressed, 4, ov::element::Type_t::f16, 5, 16, 96, 64, 1, {0, 2, 1, 3}});

    // Compressed
    p.push_back({with_rearrange, with_mask, !with_scale, causal, compressed, 1, ov::element::Type_t::f16, 10, 1, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, compressed, 1, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, compressed, 1, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, compressed, 1, ov::element::Type_t::f16, 10, 4, 128, 96, 1, {1, 2, 0, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, compressed, 1, ov::element::Type_t::f16, 10, 4, 128, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, compressed, 1, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {1, 2, 0, 3}});

    // Compressed beam search (batch > 1 exercises indirect sdpa_opt path on IMMAD)
    p.push_back({with_rearrange, with_mask, !with_scale, causal, compressed, 2, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});

    // Boolean mask: the SDPA must stay fused.
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::f16, 10, 1, 64, 64, 1, {0, 1, 2, 3}, 7, true});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 2, 1, 3}, 7, true});
    p.push_back({!with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 2, 1, 3}, 7, true});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 1, ov::element::Type_t::f16, 10, 1, 64, 64, 1, {0, 1, 2, 3}, 7, true});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, !compressed, 2, ov::element::Type_t::f16, 10, 4, 64, 64, 1, {0, 2, 1, 3}, 7, true});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {0, 1, 2, 3}, 7, true});

    // BF16 mirrors of the f16 coverage above (exercises sdpa_ocl.cl on its lane and sdpa_opt.cl for bf16).
    p.push_back({with_rearrange, !with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::bf16, 10, 1, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});
    p.push_back({!with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});
    p.push_back({!with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {1, 2, 0, 3}});

    // Multi heads
    p.push_back({with_rearrange, !with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::bf16, 10, 1, 128, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::bf16, 10, 4, 128, 96, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::bf16, 5, 1, 96, 128, 1, {0, 2, 1, 3}});
    p.push_back({!with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::bf16, 10, 4, 128, 96, 1, {0, 2, 1, 3}});
    p.push_back({!with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::bf16, 19, 4, 192, 64, 1, {1, 2, 0, 3}});

    // Beam search
    p.push_back({with_rearrange, !with_mask, !with_scale, !causal, !compressed, 2, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, !with_mask, !with_scale, !causal, !compressed, 4, ov::element::Type_t::bf16, 5, 16, 64, 64, 1, {0, 2, 1, 3}});

    p.push_back({with_rearrange, !with_mask, !with_scale, !causal, !compressed, 2, ov::element::Type_t::bf16, 10, 4, 128, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, !with_mask, !with_scale, !causal, !compressed, 4, ov::element::Type_t::bf16, 5, 16, 192, 96, 1, {0, 2, 1, 3}});

    // Compressed
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 1, ov::element::Type_t::bf16, 10, 1, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 1, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 1, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 1, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {1, 2, 0, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 1, ov::element::Type_t::bf16, 10, 4, 128, 96, 1, {1, 2, 0, 3}});

    // Compressed beam search (batch > 1 exercises indirect sdpa_opt path on IMMAD)
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 2, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});

    /* -- causal mask -- */

    p.push_back({with_rearrange, !with_mask, !with_scale, causal, !compressed, 1, ov::element::Type_t::bf16, 10, 1, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, !compressed, 1, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, !compressed, 1, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});
    p.push_back({!with_rearrange, with_mask, !with_scale, causal, !compressed, 1, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, !compressed, 1, ov::element::Type_t::bf16, 10, 4, 128, 64, 1, {0, 2, 1, 3}});
    p.push_back({!with_rearrange, with_mask, !with_scale, causal, !compressed, 1, ov::element::Type_t::bf16, 5, 4, 64, 96, 1, {0, 1, 2, 3}});

    // Beam search
    p.push_back({with_rearrange, !with_mask, !with_scale, causal, !compressed, 2, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, !with_mask, !with_scale, causal, !compressed, 4, ov::element::Type_t::bf16, 5, 16, 64, 64, 1, {0, 2, 1, 3}});
    p.push_back({with_rearrange, !with_mask, !with_scale, causal, !compressed, 2, ov::element::Type_t::bf16, 10, 4, 96, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, !with_mask, !with_scale, causal, !compressed, 4, ov::element::Type_t::bf16, 5, 16, 96, 64, 1, {0, 2, 1, 3}});

    // Compressed
    p.push_back({with_rearrange, with_mask, !with_scale, causal, compressed, 1, ov::element::Type_t::bf16, 10, 1, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, compressed, 1, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, compressed, 1, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, compressed, 1, ov::element::Type_t::bf16, 10, 4, 128, 96, 1, {1, 2, 0, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, compressed, 1, ov::element::Type_t::bf16, 10, 4, 128, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, with_mask, !with_scale, causal, compressed, 1, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {1, 2, 0, 3}});

    // Compressed beam search (batch > 1 exercises indirect sdpa_opt path on IMMAD)
    p.push_back({with_rearrange, with_mask, !with_scale, causal, compressed, 2, ov::element::Type_t::bf16, 10, 4, 64, 64, 1, {0, 2, 1, 3}});

    // Compressed KV-cache: the new token must be appended by the dynamic quantize kernel that supports append mode.
    for (size_t hs : {32u, 80u, 96u, 128u, 192u, 256u, 512u}) {
        // The test mask is not shifted by the past length, so at q=1 only the first key is visible and the appended token is not checked.
        p.push_back({with_rearrange, with_mask, !with_scale, !causal, compressed, 1, ov::element::Type_t::f16, 5, 4, hs, hs, 1, {0, 1, 2, 3}});
        // Without a mask all keys are visible, so the appended token contributes to the result.
        p.push_back({with_rearrange, !with_mask, !with_scale, !causal, compressed, 1, ov::element::Type_t::f16, 5, 4, hs, hs, 1, {0, 1, 2, 3}});
    }
    // Same head size without compression
    p.push_back({with_rearrange, with_mask, !with_scale, !causal, !compressed, 1, ov::element::Type_t::f16, 5, 4, 512, 512, 1, {0, 1, 2, 3}});

    // A 200-step decode outgrows the preallocated compressed cache, so it is reallocated and the old rows are copied.
    p.push_back({with_rearrange, !with_mask, !with_scale, causal, compressed, 1, ov::element::Type_t::f16, 200, 4, 64, 64, 1, {0, 1, 2, 3}});
    p.push_back({with_rearrange, !with_mask, !with_scale, causal, compressed, 1, ov::element::Type_t::f16, 200, 4, 128, 128, 1, {0, 2, 1, 3}});

    return p;
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         SDPAWithKVCacheTest,
                         ::testing::ValuesIn(get_test_params()),
                         SDPAWithKVCacheTest::get_test_case_name);

}  // namespace
