// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "common_test_utils/ov_plugin_cache.hpp"
#include "common_test_utils/test_constants.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"

// Rank-3 ScaledDotProductAttention (Q/K/V [B, L, E]) with an attention mask or without one, executed end to end and compared
// with an fp32 reference over the same f16 inputs. Dynamic: batch and sequence lengths are dynamic in one compiled model, the
// op is not decomposed and reaches the fused kernel. Static: one compiled model per shape; an XMX device decomposes it
// (should_decompose_sdpa_for_memory_size()) and a device without XMX runs the fused kernel, so the static variants check the
// numbers on whichever path the device takes.
//
// The rank-3 mask [B, Lq, Lk] is aligned with Q/K/V, which the kernel sees as [B, 1, L, E]. Guards canonicalizing it to
// [1, B, Lq, Lk], which makes the kernel read B as the head count and use mask[0] for every batch. The other 3D tests use a
// batch-1 mask or the base generator's mask data (period 2), so neither can see it: this test draws every mask element
// independently. Batch-1 and rank-2 masks (numpy-broadcast over the batch) and no mask are the controls.
// A negative constant scale must not reach sdpa_ocl, whose softmax maximum is taken before the scale.
namespace {

enum class MaskKind { PER_BATCH, BATCH1, RANK2, NONE };

struct SDPA3DMaskParams {
    size_t head_size;
    MaskKind mask;
    bool dynamic;
    float scale = 0.0f;  // a constant scale input; 0: none (1 / sqrt(head_size))
};

struct Step {
    size_t batch, seq_q, seq_kv;
};

std::shared_ptr<ov::Model> make_sdpa_model(const SDPA3DMaskParams& p, const Step& s) {
    const auto f16 = ov::element::f16;
    const auto D = static_cast<int64_t>(p.head_size);
    const auto dim = [&](size_t value) {
        return p.dynamic ? ov::Dimension::dynamic() : ov::Dimension(static_cast<int64_t>(value));
    };
    const auto mask_batch = p.mask == MaskKind::PER_BATCH ? dim(s.batch) : ov::Dimension(p.dynamic ? -1 : 1);
    auto query = std::make_shared<ov::op::v0::Parameter>(f16, ov::PartialShape{dim(s.batch), dim(s.seq_q), D});
    auto key = std::make_shared<ov::op::v0::Parameter>(f16, ov::PartialShape{dim(s.batch), dim(s.seq_kv), D});
    auto value = std::make_shared<ov::op::v0::Parameter>(f16, ov::PartialShape{dim(s.batch), dim(s.seq_kv), D});
    ov::ParameterVector params{query, key, value};
    std::shared_ptr<ov::Node> sdpa;
    if (p.mask == MaskKind::NONE) {
        sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(query, key, value, false);
    } else {
        auto mask = std::make_shared<ov::op::v0::Parameter>(
            f16,
            p.mask == MaskKind::RANK2 ? ov::PartialShape{dim(s.seq_q), dim(s.seq_kv)} : ov::PartialShape{mask_batch, dim(s.seq_q), dim(s.seq_kv)});
        params.push_back(mask);
        if (p.scale != 0.0f) {
            auto scale = ov::op::v0::Constant::create(f16, ov::Shape{1}, {p.scale});
            sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(query, key, value, mask, scale, false);
        } else {
            sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(query, key, value, mask, false);
        }
    }
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(sdpa)}, params);
}

ov::Tensor random_tensor(const ov::Shape& shape, std::mt19937& gen, float lo, float hi) {
    ov::Tensor tensor(ov::element::f16, shape);
    std::uniform_real_distribution<float> dist(lo, hi);
    auto* data = tensor.data<ov::float16>();
    for (size_t i = 0; i < tensor.get_size(); ++i) {
        data[i] = ov::float16(dist(gen));
    }
    return tensor;
}

// fp32 attention, opset13 semantics: the mask is [B, Lq, Lk] (PER_BATCH), [1, Lq, Lk] (BATCH1), [Lq, Lk] (RANK2) or absent (NONE).
std::vector<float> reference(const std::vector<ov::Tensor>& in, const Step& s, size_t D, MaskKind mask_kind, float scale_input) {
    const auto* q = in[0].data<const ov::float16>();
    const auto* k = in[1].data<const ov::float16>();
    const auto* v = in[2].data<const ov::float16>();
    const auto* m = mask_kind == MaskKind::NONE ? nullptr : in[3].data<const ov::float16>();
    const float scale = scale_input != 0.0f ? scale_input : 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> out(s.batch * s.seq_q * D, 0.0f);
    std::vector<float> p(s.seq_kv);
    for (size_t b = 0; b < s.batch; ++b) {
        const auto* mb = m ? m + (mask_kind == MaskKind::PER_BATCH ? b * s.seq_q * s.seq_kv : 0) : nullptr;
        for (size_t i = 0; i < s.seq_q; ++i) {
            float max_logit = -std::numeric_limits<float>::infinity();
            for (size_t j = 0; j < s.seq_kv; ++j) {
                float dot = 0.0f;
                for (size_t d = 0; d < D; ++d) {
                    dot += static_cast<float>(q[(b * s.seq_q + i) * D + d]) * static_cast<float>(k[(b * s.seq_kv + j) * D + d]);
                }
                p[j] = dot * scale + (mb ? static_cast<float>(mb[i * s.seq_kv + j]) : 0.0f);
                max_logit = std::max(max_logit, p[j]);
            }
            float sum = 0.0f;
            for (size_t j = 0; j < s.seq_kv; ++j) {
                p[j] = std::exp(p[j] - max_logit);
                sum += p[j];
            }
            float* o = out.data() + (b * s.seq_q + i) * D;
            for (size_t j = 0; j < s.seq_kv; ++j) {
                for (size_t d = 0; d < D; ++d) {
                    o[d] += p[j] / sum * static_cast<float>(v[(b * s.seq_kv + j) * D + d]);
                }
            }
        }
    }
    return out;
}

size_t count_fused_sdpa(const ov::CompiledModel& compiled) {
    size_t count = 0;
    for (const auto& op : compiled.get_runtime_model()->get_ordered_ops()) {
        const auto& rt_info = op->get_rt_info();
        const auto it = rt_info.find("layerType");
        if (it != rt_info.end() && it->second.as<std::string>() == "scaled_dot_product_attention") {
            ++count;
        }
    }
    return count;
}

class SDPA3DBatchMaskTest : public ::testing::TestWithParam<SDPA3DMaskParams> {
public:
    static std::string get_test_case_name(const ::testing::TestParamInfo<SDPA3DMaskParams>& info) {
        const auto& p = info.param;
        const char* names[] = {"per_batch_mask", "batch1_mask", "rank2_mask", "no_mask"};
        return "D" + std::to_string(p.head_size) + "_" + names[static_cast<int>(p.mask)] + (p.scale < 0.0f ? "_neg_scale" : "") +
               (p.dynamic ? "_dynamic" : "_static");
    }
};

TEST_P(SDPA3DBatchMaskTest, MatchesReference) {
    const auto& p = GetParam();
    auto core = ov::test::utils::PluginCache::get().core();
    // The shape that exposes the mask bug first, then equal lengths, a single-token step, batch 1 (the control), and an odd length.
    // The last step has a tight mask row pitch (144 B) and an off-64B batch slice: the 2D mask block read must stay off it.
    const std::vector<Step> steps = {{10, 1024, 77}, {4, 64, 64}, {3, 1, 200}, {1, 128, 128}, {2, 33, 77}, {2, 17, 72}};

    ov::CompiledModel gpu_model;
    ov::InferRequest gpu;
    const auto compile = [&](const Step& s) {
        gpu_model = core->compile_model(make_sdpa_model(p, s), ov::test::utils::DEVICE_GPU, ov::hint::inference_precision(ov::element::f16));
        gpu = gpu_model.create_infer_request();
    };
    if (p.dynamic) {
        compile(steps.front());
    }

    std::mt19937 gen(static_cast<uint32_t>(p.head_size * 10 + static_cast<size_t>(p.mask)));
    bool checked_fused = false;
    for (const auto& s : steps) {
        SCOPED_TRACE("B " + std::to_string(s.batch) + ", Lq " + std::to_string(s.seq_q) + ", Lk " + std::to_string(s.seq_kv));
        if (!p.dynamic) {
            compile(s);
        }
        const size_t D = p.head_size;
        std::vector<ov::Tensor> inputs;
        inputs.reserve(4);
        inputs.push_back(random_tensor({s.batch, s.seq_q, D}, gen, -1.0f, 1.0f));
        inputs.push_back(random_tensor({s.batch, s.seq_kv, D}, gen, -1.0f, 1.0f));
        inputs.push_back(random_tensor({s.batch, s.seq_kv, D}, gen, -1.0f, 1.0f));
        // Every element independent, wide range: the mask decides the softmax, so a mask row of another batch shows.
        switch (p.mask) {
        case MaskKind::PER_BATCH:
            inputs.push_back(random_tensor({s.batch, s.seq_q, s.seq_kv}, gen, -3.0f, 0.0f));
            break;
        case MaskKind::BATCH1:
            inputs.push_back(random_tensor({1, s.seq_q, s.seq_kv}, gen, -3.0f, 0.0f));
            break;
        case MaskKind::RANK2:
            inputs.push_back(random_tensor({s.seq_q, s.seq_kv}, gen, -3.0f, 0.0f));
            break;
        case MaskKind::NONE:
            break;
        }
        for (size_t i = 0; i < inputs.size(); ++i) {
            gpu.set_input_tensor(i, inputs[i]);
        }
        gpu.infer();

        if (p.dynamic && !checked_fused) {
            // A decomposed SDPA would pass without touching the kernel this test is about.
            EXPECT_EQ(count_fused_sdpa(gpu_model), 1u) << "SDPA is not fused: the test no longer exercises the SDPA kernel";
            checked_fused = true;
        }

        const auto actual = gpu.get_output_tensor(0);
        ASSERT_EQ(actual.get_shape(), (ov::Shape{s.batch, s.seq_q, D}));
        ASSERT_EQ(actual.get_element_type(), ov::element::f16);
        const auto e = reference(inputs, s, D, p.mask, p.scale);
        ASSERT_EQ(e.size(), actual.get_size());
        // f16 inputs are exact in the reference, so this is the kernel's f16 compute error (about 1e-3).
        const float tolerance = 0.01f;
        const auto* a = actual.data<const ov::float16>();
        size_t mismatches = 0;
        float max_diff = 0.0f;
        size_t first_mismatch = 0;
        for (size_t i = 0; i < e.size(); ++i) {
            const float diff = std::fabs(e[i] - static_cast<float>(a[i]));
            if (!(diff <= tolerance)) {  // NaN counts as a mismatch
                if (mismatches++ == 0) {
                    first_mismatch = i;
                }
            }
            if (diff > max_diff || std::isnan(diff)) {
                max_diff = diff;
            }
        }
        EXPECT_EQ(mismatches, 0u) << mismatches << " of " << e.size() << " elements off by more than " << tolerance << ", max diff " << max_diff
                                  << ", first at batch " << first_mismatch / (s.seq_q * D) << " (expected " << e[first_mismatch] << ", actual "
                                  << static_cast<float>(a[first_mismatch]) << ")";
    }
}

std::vector<SDPA3DMaskParams> make_params() {
    std::vector<SDPA3DMaskParams> params;
    for (const bool dynamic : {true, false}) {
        for (const size_t head_size : {64, 72, 128}) {
            for (const auto mask : {MaskKind::PER_BATCH, MaskKind::BATCH1, MaskKind::RANK2, MaskKind::NONE}) {
                params.push_back({head_size, mask, dynamic});
            }
        }
        params.push_back({64, MaskKind::PER_BATCH, dynamic, -0.125f});
    }
    return params;
}

INSTANTIATE_TEST_SUITE_P(smoke_SDPA3DBatchMask, SDPA3DBatchMaskTest, ::testing::ValuesIn(make_params()), SDPA3DBatchMaskTest::get_test_case_name);

// A static rank-3 SDPA whose mask broadcasts the output past Q / K / V (more queries than Q or a larger batch). The
// GPU shape inference leaves the mask out and the fused kernel takes its queries from Q, so such an op keeps the decomposition
// (is_fused_sdpa_ocl_3d_faster()). Compared with an fp32 reference over the same f16 values, and with the shape of the core
// shape inference (the TEMPLATE plugin's reference crashed on these shapes). A mask aligned with Q is the
// control (it stays fused where sdpa_ocl serves rank 3). Skipped without XMX: a static rank-3 op stays fused there, on master
// too (docs/sdpa_ocl.md, "Known issues").
struct SDPA3DExpandingMaskParams {
    std::string name;
    ov::Shape q;  // [B, Lq, E]; K and V are [B, S, E]
    size_t seq_kv;
    ov::Shape mask;
};

std::shared_ptr<ov::Model> make_expanding_mask_model(const SDPA3DExpandingMaskParams& p) {
    const auto et = ov::element::f16;
    const ov::Shape kv{p.q[0], p.seq_kv, p.q[2]};
    auto query = std::make_shared<ov::op::v0::Parameter>(et, p.q);
    auto key = std::make_shared<ov::op::v0::Parameter>(et, kv);
    auto value = std::make_shared<ov::op::v0::Parameter>(et, kv);
    auto mask = std::make_shared<ov::op::v0::Parameter>(et, p.mask);
    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(query, key, value, mask, false);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(sdpa)}, ov::ParameterVector{query, key, value, mask});
}

// fp32 attention with numpy broadcasting: Q / K / V [B, Lq or S, E] (one batch) and the mask's batch dims and rows broadcast into
// `out_shape`, which may have more batch dims than Q.
std::vector<float> broadcast_reference(const std::vector<ov::Tensor>& in, const ov::Shape& out_shape) {
    const auto& qs = in[0].get_shape();
    const auto& ms = in[3].get_shape();
    const size_t D = qs[2];
    const size_t S = in[1].get_shape()[1];
    const size_t nl = out_shape.size() - 2;
    const size_t nm = ms.size() - 2;
    const size_t L = out_shape[nl];
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const auto* q = in[0].data<const ov::float16>();
    const auto* k = in[1].data<const ov::float16>();
    const auto* v = in[2].data<const ov::float16>();
    const auto* m = in[3].data<const ov::float16>();
    size_t batches = 1;
    for (size_t a = 0; a < nl; ++a) {
        batches *= out_shape[a];
    }
    std::vector<float> out(batches * L * D, 0.0f);
    std::vector<float> p(S);
    std::vector<size_t> idx(nl);
    for (size_t n = 0; n < batches; ++n) {
        for (size_t t = n, a = nl; a-- > 0;) {
            idx[a] = t % out_shape[a];
            t /= out_shape[a];
        }
        const size_t b = qs[0] == 1 ? 0 : idx[nl - 1];
        size_t m_batch = 0;
        for (size_t a = 0; a < nm; ++a) {
            m_batch = m_batch * ms[a] + (ms[a] == 1 ? 0 : idx[nl - nm + a]);
        }
        const auto* mb = m + m_batch * ms[nm] * ms[nm + 1];
        for (size_t i = 0; i < L; ++i) {
            const size_t qi = qs[1] == 1 ? 0 : i;
            const size_t mi = ms[nm] == 1 ? 0 : i;
            float max_logit = -std::numeric_limits<float>::infinity();
            for (size_t j = 0; j < S; ++j) {
                float dot = 0.0f;
                for (size_t d = 0; d < D; ++d) {
                    dot += static_cast<float>(q[(b * qs[1] + qi) * D + d]) * static_cast<float>(k[(b * S + j) * D + d]);
                }
                p[j] = dot * scale + static_cast<float>(mb[mi * ms[nm + 1] + (ms[nm + 1] == 1 ? 0 : j)]);
                max_logit = std::max(max_logit, p[j]);
            }
            float sum = 0.0f;
            for (size_t j = 0; j < S; ++j) {
                p[j] = std::exp(p[j] - max_logit);
                sum += p[j];
            }
            float* o = out.data() + (n * L + i) * D;
            for (size_t j = 0; j < S; ++j) {
                for (size_t d = 0; d < D; ++d) {
                    o[d] += p[j] / sum * static_cast<float>(v[(b * S + j) * D + d]);
                }
            }
        }
    }
    return out;
}

class SDPA3DExpandingMaskTest : public ::testing::TestWithParam<SDPA3DExpandingMaskParams> {
public:
    static std::string get_test_case_name(const ::testing::TestParamInfo<SDPA3DExpandingMaskParams>& info) {
        return info.param.name;
    }
};

TEST_P(SDPA3DExpandingMaskTest, MatchesReference) {
    const auto& p = GetParam();
    auto core = ov::test::utils::PluginCache::get().core();
    const auto caps = core->get_property(ov::test::utils::DEVICE_GPU, ov::device::capabilities);
    if (std::find(caps.cbegin(), caps.cend(), ov::intel_gpu::capability::HW_MATMUL) == caps.cend()) {
        GTEST_SKIP() << "without XMX a static rank-3 SDPA stays fused, on master too";
    }
    const auto model = make_expanding_mask_model(p);
    auto compiled = core->compile_model(model, ov::test::utils::DEVICE_GPU, ov::hint::inference_precision(ov::element::f16));
    auto request = compiled.create_infer_request();

    std::mt19937 gen(static_cast<uint32_t>(p.mask.size() * 100 + p.q[1]));
    std::vector<ov::Tensor> inputs;
    for (size_t i = 0; i < model->get_parameters().size(); ++i) {
        const bool is_mask = i == 3;
        inputs.push_back(random_tensor(model->get_parameters()[i]->get_shape(), gen, is_mask ? -3.0f : -1.0f, is_mask ? 0.0f : 1.0f));
        request.set_input_tensor(i, inputs.back());
    }
    request.infer();

    const auto actual = request.get_output_tensor(0);
    ASSERT_EQ(actual.get_shape(), model->get_output_shape(0));
    ASSERT_EQ(actual.get_element_type(), ov::element::f16);
    const auto e = broadcast_reference(inputs, model->get_output_shape(0));
    ASSERT_EQ(e.size(), actual.get_size());
    const auto* a = actual.data<const ov::float16>();
    size_t mismatches = 0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < e.size(); ++i) {
        const float diff = std::fabs(e[i] - static_cast<float>(a[i]));
        if (!(diff <= 0.01f)) {  // NaN counts as a mismatch
            ++mismatches;
        }
        if (diff > max_diff || std::isnan(diff)) {
            max_diff = diff;
        }
    }
    EXPECT_EQ(mismatches, 0u) << mismatches << " of " << e.size() << " elements off by more than 0.01, max diff " << max_diff;
}

INSTANTIATE_TEST_SUITE_P(smoke_SDPA3DExpandingMask,
                         SDPA3DExpandingMaskTest,
                         ::testing::Values(SDPA3DExpandingMaskParams{"queries_from_mask", {2, 1, 64}, 128, {2, 32, 128}},
                                           SDPA3DExpandingMaskParams{"queries_from_rank2_mask", {2, 1, 64}, 128, {32, 128}},
                                           SDPA3DExpandingMaskParams{"batch_from_mask", {1, 32, 64}, 128, {2, 32, 128}},
                                           SDPA3DExpandingMaskParams{"aligned_mask", {2, 32, 64}, 128, {2, 32, 128}}),
                         SDPA3DExpandingMaskTest::get_test_case_name);

// A mask that reaches the SDPA as an in-place crop (here an output of VariadicSplit) is a padded view of its source. The kernel
// takes the mask at rank 4 (SDPABase::static_canonicalize_shapes()): a rank-2 mask, or a rank-3 one next to a rank-4 Q, is
// extended from the begin, a rank-3 one of a rank-3 Q gets the num_heads axis. The padding and its dynamic-pad bits must
// move with the axes, or the kernel reads the mask from the wrong origin or with the wrong row pitch. Each crop keeps that
// misread inside the source buffer (a row crop starts at row 1 and has Lq - 1 rows after it, a key crop starts at key 0), so a
// regression shows as wrong values, not as an out-of-bounds read. Dynamic: the crop runs in place at run time with a
// dynamic padding. A static rank-4 SDPA prefers the oneDNN impl where oneDNN is built, and the crop is not fused for such a
// user: those two cases then check the values on a dense mask.
struct SDPACroppedMaskParams {
    std::string name;
    ov::Shape q;  // [B, L, E] or [B, H, L, D]; K and V take seq_kv for L
    size_t seq_kv;
    ov::Shape mask_src;
    int64_t axis;                  // VariadicSplit axis of mask_src
    std::vector<int64_t> lengths;  // VariadicSplit lengths (-1: the rest); output `part` is the mask
    size_t part;
    bool dynamic;
};

std::shared_ptr<ov::Model> make_cropped_mask_model(const SDPACroppedMaskParams& p) {
    const auto et = ov::element::f16;
    auto kv = p.q;
    kv[kv.size() - 2] = p.seq_kv;
    // Dynamic: batch and sequence of Q / K / V (heads and head size stay static) and every mask dim.
    const auto qkv_shape = [&](const ov::Shape& s) {
        ov::PartialShape ps(s);
        if (p.dynamic) {
            ps[0] = ov::Dimension::dynamic();
            ps[ps.size() - 2] = ov::Dimension::dynamic();
        }
        return ps;
    };
    auto query = std::make_shared<ov::op::v0::Parameter>(et, qkv_shape(p.q));
    auto key = std::make_shared<ov::op::v0::Parameter>(et, qkv_shape(kv));
    auto value = std::make_shared<ov::op::v0::Parameter>(et, qkv_shape(kv));
    auto mask_src =
        std::make_shared<ov::op::v0::Parameter>(et,
                                                p.dynamic ? ov::PartialShape::dynamic(static_cast<int64_t>(p.mask_src.size())) : ov::PartialShape(p.mask_src));
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(mask_src,
                                                             ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {p.axis}),
                                                             ov::op::v0::Constant::create(ov::element::i64, ov::Shape{p.lengths.size()}, p.lengths));
    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(query, key, value, split->output(p.part), false);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(sdpa)}, ov::ParameterVector{query, key, value, mask_src});
}

// The VariadicSplit output `part` of `src`, as a dense tensor.
ov::Tensor crop_reference(const ov::Tensor& src, size_t axis, const std::vector<int64_t>& lengths, size_t part) {
    auto shape = src.get_shape();
    const size_t n = shape[axis];
    size_t begin = 0;
    for (size_t i = 0; i < part; ++i) {
        begin += static_cast<size_t>(lengths[i]);
    }
    const size_t length = lengths[part] >= 0 ? static_cast<size_t>(lengths[part]) : n - begin;
    size_t outer = 1;
    size_t inner = 1;
    for (size_t a = 0; a < shape.size(); ++a) {
        if (a < axis) {
            outer *= shape[a];
        } else if (a > axis) {
            inner *= shape[a];
        }
    }
    shape[axis] = length;
    ov::Tensor out(ov::element::f16, shape);
    const auto* s = src.data<const ov::float16>();
    auto* d = out.data<ov::float16>();
    for (size_t o = 0; o < outer; ++o) {
        std::copy_n(s + (o * n + begin) * inner, length * inner, d + o * length * inner);
    }
    return out;
}

class SDPACroppedMaskTest : public ::testing::TestWithParam<SDPACroppedMaskParams> {
public:
    static std::string get_test_case_name(const ::testing::TestParamInfo<SDPACroppedMaskParams>& info) {
        return info.param.name + (info.param.dynamic ? "_dynamic" : "_static");
    }
};

TEST_P(SDPACroppedMaskTest, MatchesReference) {
    const auto& p = GetParam();
    auto core = ov::test::utils::PluginCache::get().core();
    auto compiled = core->compile_model(make_cropped_mask_model(p), ov::test::utils::DEVICE_GPU, ov::hint::inference_precision(ov::element::f16));
    auto request = compiled.create_infer_request();

    auto kv = p.q;
    kv[kv.size() - 2] = p.seq_kv;
    std::mt19937 gen(static_cast<uint32_t>(p.q.size() * 1000 + p.mask_src.size() * 100 + static_cast<size_t>(p.axis)));
    std::vector<ov::Tensor> inputs{random_tensor(p.q, gen, -1.0f, 1.0f),
                                   random_tensor(kv, gen, -1.0f, 1.0f),
                                   random_tensor(kv, gen, -1.0f, 1.0f),
                                   random_tensor(p.mask_src, gen, -3.0f, 0.0f)};
    for (size_t i = 0; i < inputs.size(); ++i) {
        request.set_input_tensor(i, inputs[i]);
    }
    request.infer();
    // A decomposed SDPA would pass without reading the padded mask.
    EXPECT_EQ(count_fused_sdpa(compiled), 1u) << "SDPA is not fused: the test no longer exercises the SDPA kernel";

    const auto actual = request.get_output_tensor(0);
    ASSERT_EQ(actual.get_shape(), p.q);
    ASSERT_EQ(actual.get_element_type(), ov::element::f16);
    // broadcast_reference() takes one batch dim: the leading dims of Q / K / V as one (B is 1 where a rank-3 mask meets a
    // rank-4 Q, so its dim lines up with the heads).
    const size_t L = p.q[p.q.size() - 2];
    const size_t D = p.q.back();
    const size_t n = ov::shape_size(p.q) / (L * D);
    std::vector<ov::Tensor> ref_inputs{ov::Tensor(ov::element::f16, ov::Shape{n, L, D}, inputs[0].data()),
                                       ov::Tensor(ov::element::f16, ov::Shape{n, p.seq_kv, D}, inputs[1].data()),
                                       ov::Tensor(ov::element::f16, ov::Shape{n, p.seq_kv, D}, inputs[2].data()),
                                       crop_reference(inputs[3], static_cast<size_t>(p.axis), p.lengths, p.part)};
    const auto e = broadcast_reference(ref_inputs, ov::Shape{n, L, D});
    ASSERT_EQ(e.size(), actual.get_size());
    const auto* a = actual.data<const ov::float16>();
    size_t mismatches = 0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < e.size(); ++i) {
        const float diff = std::fabs(e[i] - static_cast<float>(a[i]));
        if (!(diff <= 0.01f)) {  // NaN counts as a mismatch
            ++mismatches;
        }
        if (diff > max_diff || std::isnan(diff)) {
            max_diff = diff;
        }
    }
    EXPECT_EQ(mismatches, 0u) << mismatches << " of " << e.size() << " elements off by more than 0.01, max diff " << max_diff;
}

std::vector<SDPACroppedMaskParams> make_cropped_mask_params() {
    // Rows 1..32 of 64 (lower pad 1, upper 31), keys 0..127 of 144 (upper pad 16).
    const std::vector<SDPACroppedMaskParams> cases = {
        {"rank3_q_rank2_mask_rows", {2, 32, 64}, 128, {64, 128}, 0, {1, 32, -1}, 1, false},
        {"rank3_q_rank2_mask_keys", {2, 32, 64}, 128, {32, 144}, 1, {128, -1}, 0, false},
        {"rank3_q_rank3_mask_rows", {2, 32, 64}, 128, {2, 64, 128}, 1, {1, 32, -1}, 1, false},
        {"rank4_q_rank2_mask_rows", {1, 4, 32, 64}, 128, {64, 128}, 0, {1, 32, -1}, 1, false},
        {"rank4_q_rank3_mask_rows", {1, 4, 32, 64}, 128, {4, 64, 128}, 1, {1, 32, -1}, 1, false},
    };
    std::vector<SDPACroppedMaskParams> params;
    for (const bool dynamic : {false, true}) {
        for (auto c : cases) {
            c.dynamic = dynamic;
            params.push_back(c);
        }
    }
    return params;
}

INSTANTIATE_TEST_SUITE_P(smoke_SDPACroppedMask, SDPACroppedMaskTest, ::testing::ValuesIn(make_cropped_mask_params()), SDPACroppedMaskTest::get_test_case_name);

}  // namespace
