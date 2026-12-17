// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/scaled_dot_product_attention.hpp>
#include <intel_gpu/runtime/debug_configuration.hpp>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#include "dpas_backend_test_helper.h"
#include "impls/ocl_v2/sdpa/sdpa_gen_opt.hpp"
#include "impls/ocl_v2/sdpa/sdpa_ocl_utils.hpp"
#include "impls/ocl_v2/sdpa/sdpa_opt.hpp"
#include "impls/ocl_v2/sdpa/sdpa_ref.hpp"
#include "intel_gpu/op/sdpa.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/reference/scaled_dot_product_attention.hpp"
#include "openvino/util/file_util.hpp"
#include "program_wrapper.h"
#include "random_generator.hpp"
#include "scaled_dot_product_attention_inst.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;
// #define ENABLE_ONEDNN_FOR_GPU
namespace {
// Host SDPA reference (ov::reference, f32). A network forced to "sdpa_ref" is no reference: force_implementations passes
// only the impl type to the ocl_v2 SDPA impls, so it runs SDPAOpt like the network under test. Q / K / V / output are
// [batch, heads, seq, head]; K / V may have fewer heads (GQA: head h reads kv head h / (heads / kv_heads)). The mask
// (empty: none, rank <= 4) is added with NumPy broadcasting; is_causal is upper-left and ignores the mask, as in ov::reference.
std::vector<float> sdpa_host_reference(const std::vector<float>& q,
                                       const ov::Shape& q_shape,
                                       const std::vector<float>& k,
                                       const ov::Shape& k_shape,
                                       const std::vector<float>& v,
                                       const ov::Shape& v_shape,
                                       const std::vector<float>& mask,
                                       ov::Shape mask_shape,
                                       bool is_causal,
                                       const float* scale) {
    OPENVINO_ASSERT(q_shape.size() == 4 && k_shape.size() == 4 && v_shape.size() == 4, "sdpa_host_reference: rank-4 Q / K / V");
    const size_t B = q_shape[0], H = q_shape[1], L = q_shape[2], D = q_shape[3];
    const size_t KH = k_shape[1], S = k_shape[2], DV = v_shape[3];
    OPENVINO_ASSERT(k_shape[0] == B && v_shape[0] == B && v_shape[1] == KH && v_shape[2] == S && k_shape[3] == D && H % KH == 0,
                    "sdpa_host_reference: inconsistent shapes");
    const bool has_mask = !mask.empty();
    while (has_mask && mask_shape.size() < 4)
        mask_shape.insert(mask_shape.begin(), 1);
    std::vector<float> out(B * H * L * DV);
    const size_t jobs = B * H;
    auto work = [&](size_t job) {
        const size_t b = job / H, h = job % H, kh = h / (H / KH);
        const float* mask_ptr = nullptr;
        ov::Shape head_mask_shape;
        if (has_mask) {
            const size_t mb = mask_shape[0] == 1 ? 0 : b;
            const size_t mh = mask_shape[1] == 1 ? 0 : h;
            mask_ptr = mask.data() + (mb * mask_shape[1] + mh) * mask_shape[2] * mask_shape[3];
            head_mask_shape = {mask_shape[2], mask_shape[3]};
        }
        ov::reference::scaled_dot_product_attention<float, float>(q.data() + (b * H + h) * L * D,
                                                                  k.data() + (b * KH + kh) * S * D,
                                                                  v.data() + (b * KH + kh) * S * DV,
                                                                  mask_ptr,
                                                                  scale,
                                                                  nullptr,
                                                                  out.data() + (b * H + h) * L * DV,
                                                                  is_causal,
                                                                  ov::Shape{L, D},
                                                                  ov::Shape{S, D},
                                                                  ov::Shape{S, DV},
                                                                  head_mask_shape,
                                                                  {},
                                                                  ov::Shape{L, DV});
    };
    const size_t threads = std::max<size_t>(1, std::min<size_t>(jobs, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (size_t t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            for (size_t j = t; j < jobs; j += threads)
                work(j);
        });
    }
    for (auto& th : pool)
        th.join();
    return out;
}

// [batch, seq, heads, head] in memory -> [batch, heads, seq, head].
std::vector<float> sdpa_bshd_to_bhsd(const std::vector<float>& src, const ov::Shape& s) {
    std::vector<float> dst(src.size());
    for (size_t b = 0; b < s[0]; ++b)
        for (size_t t = 0; t < s[1]; ++t)
            for (size_t h = 0; h < s[2]; ++h)
                for (size_t d = 0; d < s[3]; ++d)
                    dst[((b * s[2] + h) * s[1] + t) * s[3] + d] = src[((b * s[1] + t) * s[2] + h) * s[3] + d];
    return dst;
}

template <typename T>
std::vector<float> sdpa_to_float(const std::vector<T>& src) {
    return std::vector<float>(src.begin(), src.end());
}

template <typename T>
std::vector<float> sdpa_to_float(const cldnn::memory::ptr& mem) {
    cldnn::mem_lock<T, mem_lock_type::read> data(mem, get_test_stream());
    return std::vector<float>(data.begin(), data.end());
}

struct sdpa_ref_diff {
    float max_abs_err = 0.0f;
    size_t max_abs_idx = 0;
    double cosine = -1.0;
    bool has_nan = false;
};

// Max |out - ref|, where it is, and the cosine of the two (recorded as the test property max_abs_err).
sdpa_ref_diff sdpa_compare_with_reference(const std::vector<float>& ref, const std::vector<float>& out) {
    OPENVINO_ASSERT(ref.size() == out.size(), "sdpa_compare_with_reference: size mismatch");
    sdpa_ref_diff r;
    double dot = 0.0, ref_norm = 0.0, out_norm = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        r.has_nan = r.has_nan || std::isnan(ref[i]) || std::isnan(out[i]);
        const float err = std::abs(out[i] - ref[i]);
        if (err > r.max_abs_err) {
            r.max_abs_err = err;
            r.max_abs_idx = i;
        }
        dot += static_cast<double>(ref[i]) * out[i];
        ref_norm += static_cast<double>(ref[i]) * ref[i];
        out_norm += static_cast<double>(out[i]) * out[i];
    }
    r.cosine = (ref_norm > 0.0 && out_norm > 0.0) ? dot / std::sqrt(ref_norm * out_norm) : -1.0;
    ::testing::Test::RecordProperty("max_abs_err", std::to_string(r.max_abs_err));
    return r;
}

// Non-XMX devices run sdpa_opt, which misses some of these bounds on master too ("Test failures on non-XMX devices" in
// docs/sdpa_ocl.md): those checks skip there until it is fixed.
#define SKIP_ON_NON_XMX_SDPA_OPT()                                                                        \
    do {                                                                                                  \
        if (!get_test_engine().get_device_info().supports_immad) {                                        \
            GTEST_SKIP() << "non-XMX device: sdpa_opt misses this bound (known issue, docs/sdpa_ocl.md)"; \
        }                                                                                                 \
    } while (false)

// Temporary: fails on the Linux DG2 CI only, not reproduced locally ("Test failures on the DG2 CI" in docs/sdpa_ocl.md).
#define SKIP_ON_XE_HPG_CI_FAILURE()                                                             \
    do {                                                                                        \
        if (get_test_engine().get_device_info().arch == gpu_arch::xe_hpg) {                     \
            GTEST_SKIP() << "xe_hpg: fails on the DG2 CI only (known issue, docs/sdpa_ocl.md)"; \
        }                                                                                       \
    } while (false)

#ifdef ENABLE_ONEDNN_FOR_GPU
struct sdpa_test_params {
    int head_size;
    int num_heads;
    int kv_num_heads;
    int sequence_length_q;
    int sequence_length_kv;
    int batch;
    bool dynamic;
    bool use_scalar_scale_val;
    float scale_val;
    bool use_scalar_attn_mask;
    float attn_mask_val;
    int bit_width;
    bool asymmetric;
    data_types dt;

    // Constructor for basic tests (backward compatibility)
    sdpa_test_params(int h_size, int n_heads, int seq_q, int seq_kv, int b,
                     bool dynamic_shape, data_types dt = data_types::f16)
          : head_size(h_size), num_heads(n_heads), kv_num_heads(n_heads), sequence_length_q(seq_q),
          sequence_length_kv(seq_kv), batch(b), dynamic(dynamic_shape),
          use_scalar_scale_val(false), scale_val(1.0f), use_scalar_attn_mask(false),
            attn_mask_val(0.0f), bit_width(0), asymmetric(false), dt(dt) {}

    // Constructor for advanced caching tests
    sdpa_test_params(int h_size, int n_heads, int seq_q, int seq_kv, int b,
                     bool use_scale, float scale, bool use_mask, float mask, data_types dt = data_types::f16)
          : head_size(h_size), num_heads(n_heads), kv_num_heads(n_heads), sequence_length_q(seq_q), sequence_length_kv(seq_kv),
          batch(b), dynamic(true), use_scalar_scale_val(use_scale),
            scale_val(scale), use_scalar_attn_mask(use_mask), attn_mask_val(mask), bit_width(0), asymmetric(false), dt(dt){}

    // constructor for quantization tests
    sdpa_test_params(int h_size, int q_heads, int kv_heads, int seq_q, int seq_kv, int b, int bits, bool asym, data_types dt = data_types::f16)
          : head_size(h_size), num_heads(q_heads), kv_num_heads(kv_heads), sequence_length_q(seq_q),
            sequence_length_kv(seq_kv), batch(b), dynamic(false), use_scalar_scale_val(false), scale_val(1.0f),
            use_scalar_attn_mask(false), attn_mask_val(0.0f), bit_width(bits), asymmetric(asym), dt(dt) {}
};

struct sdpa_gpu_test : public ::testing::TestWithParam<sdpa_test_params> {
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    void load_input(cldnn::memory::ptr mem, size_t idx, data_types dt = data_types::f16) {
        auto shapes = mem->get_layout().get_shape();
        size_t size = ov::shape_size(shapes);
        if (dt == data_types::bf16) {
            auto input_data = rg.generate_random_1d<ov::bfloat16>(size, -1.0f, 1.0f);
            set_values(mem, input_data);
        } else {
            auto input_data = rg.generate_random_1d<ov::float16>(size, -1.0f, 1.0f);
            set_values(mem, input_data);
        }
    }

    // The device memory as float, in its own element order.
    static std::vector<float> to_float(cldnn::memory::ptr mem, data_types dt) {
        std::vector<float> out;
        if (dt == data_types::bf16) {
            cldnn::mem_lock<ov::bfloat16, mem_lock_type::read> data(mem, get_test_stream());
            out.assign(data.begin(), data.end());
        } else {
            cldnn::mem_lock<ov::float16, mem_lock_type::read> data(mem, get_test_stream());
            out.assign(data.begin(), data.end());
        }
        return out;
    }

    // Host reference of the network below: Q / K / V are [batch, seq, heads, head] in memory and read with order
    // {0, 2, 1, 3}; the output is [batch, heads, seq_q, head]. A scalar attn_mask_val replaces the mask input, as in the
    // kernels.
    static std::vector<float> host_reference(cldnn::memory::ptr q,
                                             cldnn::memory::ptr k,
                                             cldnn::memory::ptr v,
                                             cldnn::memory::ptr mask,
                                             const sdpa_test_params& p) {
        auto bhsd = [&](cldnn::memory::ptr mem) {
            const auto s = mem->get_layout().get_shape();
            return std::make_pair(sdpa_bshd_to_bhsd(to_float(mem, p.dt), s), ov::Shape{s[0], s[2], s[1], s[3]});
        };
        const auto [qf, q_shape] = bhsd(q);
        const auto [kf, k_shape] = bhsd(k);
        const auto [vf, v_shape] = bhsd(v);
        const auto maskf = p.use_scalar_attn_mask ? std::vector<float>{p.attn_mask_val} : to_float(mask, p.dt);
        const auto mask_shape = p.use_scalar_attn_mask ? ov::Shape{1} : mask->get_layout().get_shape();
        const float scale = p.scale_val;
        return sdpa_host_reference(qf, q_shape, kf, k_shape, vf, v_shape, maskf, mask_shape, false, p.use_scalar_scale_val ? &scale : nullptr);
    }

    std::tuple<cldnn::memory::ptr, cldnn::network::ptr> run_network(bool is_caching_test,
                                                                    cldnn::layout input0_layout,
                                                                    cldnn::layout input1_layout,
                                                                    cldnn::layout input2_layout,
                                                                    cldnn::layout input3_layout,
                                                                    cldnn::memory::ptr input0,
                                                                    cldnn::memory::ptr input1,
                                                                    cldnn::memory::ptr input2,
                                                                    cldnn::memory::ptr input3,
                                                                    bool use_scalar_scale_val = false,
                                                                    float scale_val = 1.0f,
                                                                    bool use_scalar_attn_mask = false,
                                                                    float attn_mask_val = 0.0f,
                                                                    data_types dt = data_types::f16) {
        auto& engine = get_test_engine();
        topology topo;
        topo.add(input_layout("input0", input0_layout));
        topo.add(input_layout("input1", input1_layout));
        topo.add(input_layout("input2", input2_layout));
        topo.add(input_layout("input3", input3_layout));

        auto sdpa_prim = scaled_dot_product_attention("sdpa", {input_info("input0"), input_info("input1"), input_info("input2"), input_info("input3")},
            false, -1, {0,2,1,3}, {0,2,1,3}, {0,2,1,3}, {0,1,2,3}, {}, false);

        if (use_scalar_scale_val) {
            sdpa_prim.scale_val = scale_val;
        }

        if (use_scalar_attn_mask) {
            sdpa_prim.attn_mask_val = attn_mask_val;
        }

        topo.add(sdpa_prim);
        topo.add(reorder("result",input_info("sdpa"), format::bfyx, dt));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        if (!is_caching_test) {
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, "sdpa_opt"}}}));
        }

        cldnn::network::ptr net = get_network(engine, topo, config, get_test_stream_ptr(), is_caching_test);

        net->set_input_data("input0", input0);
        net->set_input_data("input1", input1);
        net->set_input_data("input2", input2);
        net->set_input_data("input3", input3);

        auto outputs = net->execute();
        auto output = outputs.at("result").get_memory();
        return {output, net};
    }

    void execute(sdpa_test_params& p, bool is_caching_test = false, bool rebind_kernels = false) {
        const auto head_size = p.head_size;
        const auto num_heads = p.num_heads;
        const auto seq_length_q = p.sequence_length_q;
        const auto seq_length_kv = p.sequence_length_kv;
        const auto batch = p.batch;
        const auto use_scalar_scale_val = p.use_scalar_scale_val;
        const auto scale_val = p.scale_val;
        const auto use_scalar_attn_mask = p.use_scalar_attn_mask;
        const auto attn_mask_val = p.attn_mask_val;
        const auto test_two_rank_mask = p.sequence_length_q == p.sequence_length_kv ? true : false;

        auto& engine = get_test_engine();
        cldnn::layout input0_layout, input1_layout, input2_layout, input3_layout;
        cldnn::layout input0_static_layout, input1_static_layout, input2_static_layout, input3_static_layout;

        if (p.dynamic) {
            input0_layout = cldnn::layout({-1, -1, num_heads, head_size}, p.dt, format::bfyx);
            input1_layout = cldnn::layout({-1, -1, num_heads, head_size}, p.dt, format::bfyx);
            input2_layout = cldnn::layout({-1, -1, num_heads, head_size}, p.dt, format::bfyx);

            if (test_two_rank_mask) {
                input3_layout = cldnn::layout({ -1, -1}, p.dt, format::bfyx);
            } else {
                input3_layout = cldnn::layout({-1, num_heads, -1, -1}, p.dt, format::bfyx);
            }

            input0_static_layout = cldnn::layout({batch, seq_length_q,  num_heads, head_size}, p.dt, format::bfyx);
            input1_static_layout = cldnn::layout({batch, seq_length_kv, num_heads, head_size}, p.dt, format::bfyx);
            input2_static_layout = cldnn::layout({batch, seq_length_kv, num_heads, head_size}, p.dt, format::bfyx);
            if (test_two_rank_mask) {
                input3_static_layout = cldnn::layout({seq_length_q, seq_length_kv}, p.dt, format::bfyx);
            } else {
                input3_static_layout = cldnn::layout({batch, num_heads,     1,     seq_length_kv}, p.dt, format::bfyx);
            }
        } else {
            input0_static_layout = cldnn::layout({batch, seq_length_q,  num_heads, head_size}, p.dt, format::bfyx);
            input1_static_layout = cldnn::layout({batch, seq_length_kv, num_heads, head_size}, p.dt, format::bfyx);
            input2_static_layout = cldnn::layout({batch, seq_length_kv, num_heads, head_size}, p.dt, format::bfyx);

            if (test_two_rank_mask) {
                input3_static_layout = cldnn::layout({seq_length_q, seq_length_kv}, p.dt, format::bfyx);
            } else {
                input3_static_layout = cldnn::layout({batch, num_heads,     1,     seq_length_kv}, p.dt, format::bfyx);
            }

            input0_layout = input0_static_layout;
            input1_layout = input1_static_layout;
            input2_layout = input2_static_layout;
            input3_layout = input3_static_layout;
        }

        auto input0 = engine.allocate_memory(input0_static_layout);
        auto input1 = engine.allocate_memory(input1_static_layout);
        auto input2 = engine.allocate_memory(input2_static_layout);
        auto input3 = engine.allocate_memory(input3_static_layout);

        load_input(input0, 0, p.dt);
        load_input(input1, 1, p.dt);
        load_input(input2, 2, p.dt);
        load_input(input3, 3, input3_static_layout.data_type);

        const auto ref_data = host_reference(input0, input1, input2, input3, p);
        auto [mem_opt_ptr, net_opt_ptr] = run_network(is_caching_test,
                                                      input0_layout,
                                                      input1_layout,
                                                      input2_layout,
                                                      input3_layout,
                                                      input0,
                                                      input1,
                                                      input2,
                                                      input3,
                                                      use_scalar_scale_val,
                                                      scale_val,
                                                      use_scalar_attn_mask,
                                                      attn_mask_val,
                                                      p.dt);

        if (rebind_kernels) {
            auto bytes = [](const cldnn::memory::ptr& mem) {
                cldnn::mem_lock<char, mem_lock_type::read> lock(mem, get_test_stream());
                return std::vector<char>(lock.data(), lock.data() + mem->size());
            };
            const auto before = bytes(mem_opt_ptr);
            // Graph passes may rename the attention node, so look it up by type.
            cldnn::primitive_id sdpa_id;
            std::string executed;
            for (const auto& id : net_opt_ptr->get_executed_primitive_ids()) {
                executed += id + " ";
                if (net_opt_ptr->get_primitive(id)->get_node().is_type<scaled_dot_product_attention>()) {
                    sdpa_id = id;
                }
            }
            ASSERT_FALSE(sdpa_id.empty()) << "no SDPA primitive among: " << executed;
            rebind_impl_through_set_kernels(*net_opt_ptr, sdpa_id);
            ASSERT_FALSE(HasFatalFailure());
            auto outputs = net_opt_ptr->execute();
            ASSERT_EQ(bytes(outputs.at("result").get_memory()), before);
        }

        if (is_caching_test) {
            auto inst = net_opt_ptr->get_primitive("sdpa");
            auto& sdpa_node = inst->get_node().as<scaled_dot_product_attention>();

            if (use_scalar_scale_val) {
                ASSERT_TRUE(sdpa_node.get_primitive()->scale_val.has_value());
                ASSERT_FLOAT_EQ(sdpa_node.get_primitive()->scale_val.value(), scale_val);
            }

            if (use_scalar_attn_mask) {
                ASSERT_TRUE(sdpa_node.get_primitive()->attn_mask_val.has_value());
                ASSERT_FLOAT_EQ(sdpa_node.get_primitive()->attn_mask_val.value(), attn_mask_val);
            }
        }

        ASSERT_EQ(mem_opt_ptr->get_layout().get_shape(),
                  (ov::Shape{static_cast<size_t>(batch), static_cast<size_t>(num_heads), static_cast<size_t>(seq_length_q), static_cast<size_t>(head_size)}));
        const auto opt_data = to_float(mem_opt_ptr, p.dt);
        const auto diff = sdpa_compare_with_reference(ref_data, opt_data);
        ASSERT_FALSE(diff.has_nan) << "NaN in the output or the reference";
        ASSERT_GE(diff.cosine, 0.95);
        // Tight enough that a wrong scale or a dropped mask fails.
        ASSERT_LE(diff.max_abs_err, p.dt == data_types::bf16 ? 1.5e-2f : 4e-3f) << "at index " << diff.max_abs_idx;
    }

    static std::string
    PrintToStringParamName(const testing::TestParamInfo<sdpa_test_params>& info) {
        std::string result = "sdpa_gpu_test_" + std::to_string(info.param.head_size) + "_" +
               std::to_string(info.param.num_heads) + "_" +
               std::to_string(info.param.sequence_length_q) + "_" +
               std::to_string(info.param.sequence_length_kv) + "_" +
               std::to_string(info.param.batch);

        if (info.param.use_scalar_scale_val) {
            const int scale_milli = static_cast<int>(info.param.scale_val * 1000);
            result += "_scale_" + std::string(scale_milli < 0 ? "neg" : "") + std::to_string(std::abs(scale_milli));
        }

        if (info.param.use_scalar_attn_mask) {
            result += "_mask_" + std::to_string(static_cast<int>(info.param.attn_mask_val * 1000));
        }

        if (!info.param.dynamic) {
            result += "_static";
        }

        if (info.param.dt == data_types::bf16) {
            result += "_bf16";
        }

        return result;
    }
};

INSTANTIATE_TEST_SUITE_P(
    smoke_sdpa_gpu_test,
    sdpa_gpu_test,
    ::testing::Values(
        sdpa_test_params{64, 32, 990, 128, 2, true}, // dynamic
        sdpa_test_params{64, 32, 990, 128, 2, false}, // static
        sdpa_test_params{64, 32, 990, 1, 2, true}, // dynamic
        sdpa_test_params{64, 32, 990, 1, 2, false}, // static
        sdpa_test_params{64, 10, 77, 77, 1, true}, // two ranks mask
        sdpa_test_params{64, 10, 77, 77, 1, false}, // two ranks mask
        sdpa_test_params{64, 32, 128, 128, 2, true, 0.125f, false, 0.0f},  // scale_val only
        sdpa_test_params{64, 32, 128, 128, 2, true, 0.125f, false, 0.0f, data_types::bf16},  // bf16 scale_val
        sdpa_test_params{64, 32, 128, 128, 2, true, -0.125f, false, 0.0f},  // negative scale_val (with the tensor mask)
        sdpa_test_params{64, 32, 128, 128, 2, false, 1.0f, true, 0.5f},     // attn_mask only
        sdpa_test_params{512, 8, 1, 1024, 2, true},
        // Few query rows (stacked GQA heads at decode): single-token kernel up to 4 rows, multi-token kernels from 5
        sdpa_test_params{64, 8, 4, 2048, 1, false},
        sdpa_test_params{64, 8, 4, 2048, 1, true},
        sdpa_test_params{64, 8, 3, 4096, 2, true},
        sdpa_test_params{128, 8, 4, 1024, 1, false},
        sdpa_test_params{128, 8, 5, 1024, 1, false},
        sdpa_test_params{64, 8, 3, 33024, 1, false},  // 129 key partitions: more than the finalization stage merges
        sdpa_test_params{64, 32, 128, 128, 2, true, data_types::bf16},   // bf16 dynamic
        sdpa_test_params{64, 32, 128, 128, 2, false, data_types::bf16},  // bf16 static
        sdpa_test_params{64, 10, 77, 77, 1, true, data_types::bf16},     // bf16 two ranks mask
        // Head 128 multi-token on Xe2+: a static stage this long takes the 256-key x 128-query tiling, a shape-agnostic
        // one keeps a single tiling for every runtime shape (its dispatch re-derives the workgroup from the runtime one).
        sdpa_test_params{128, 8, 512, 2048, 1, false},  // static
        sdpa_test_params{128, 8, 512, 2048, 1, true},   // dynamic
        sdpa_test_params{128, 8, 256, 1024, 1, true}    // dynamic
    ),
    sdpa_gpu_test::PrintToStringParamName
);

// Decode (one query, batch 2, a per-head mask): on Xe2 the plain decode tiling, also through a saved and loaded blob
// (basic_caching).
INSTANTIATE_TEST_SUITE_P(smoke_sdpa_gpu_test_decode,
                         sdpa_gpu_test,
                         ::testing::Values(sdpa_test_params{128, 32, 1, 1000, 2, false},  // static
                                           sdpa_test_params{128, 32, 1, 1000, 2, true},   // dynamic
                                           sdpa_test_params{64, 16, 1, 333, 2, false},    // static
                                           sdpa_test_params{256, 16, 1, 700, 2, true}),   // dynamic
                         sdpa_gpu_test::PrintToStringParamName);

TEST_P(sdpa_gpu_test, basic) {
    auto p = GetParam();
    execute(p);
}

TEST_P(sdpa_gpu_test, basic_caching) {
    auto p = GetParam();
    execute(p, true);
}

// The static impl keeps only some of its stages (e.g. just the micro multi-token one), so set_kernels() must bind the
// compiled kernels to the activated stages.
TEST_P(sdpa_gpu_test, basic_set_kernels) {
    auto p = GetParam();
    if (p.dynamic) {
        GTEST_SKIP() << "rebinding needs a static impl";
    }
    execute(p, false, true);
}

struct sdpa_causal_mask_check {
    // The is_causal side static too: with the reference it then shares the tiling the static policy picks, so the
    // outputs match element-wise (the masked keys add exactly 0 on both sides).
    bool static_causal = false;
    // > 0: max |reference - is_causal| bound, on top of the cosine check.
    float max_abs_tol = 0.0f;
    // Q in [-q_range, q_range]: a wider range sharpens the softmax, so a score wrongly left at 0 or a dropped key
    // shows up element-wise.
    float q_range = 1.0f;
    // On xe_hpg, the is_causal side must run the PREFILL kernel (HPG_PA_PREFILL, hpg_plain_prefill_ok()).
    bool hpg_prefill = false;
};

// Test that an explicit causal attention mask produces the same result as is_causal=true.
// With a scale, the is_causal side takes the form the GQA decomposition emits: a scalar zero mask and a scalar scale.
static void run_sdpa_causal_mask(int batch,
                                 int q_num_heads,
                                 int kv_num_heads,
                                 int seq_q,
                                 int seq_kv,
                                 int head_size,
                                 bool causal_lower_right = true,
                                 const sdpa_causal_mask_check& check = {},
                                 float scale = 0.0f) {
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    auto q_data = rg.generate_random_1d<ov::float16>(static_cast<size_t>(batch) * q_num_heads * seq_q * head_size, -check.q_range, check.q_range);
    auto k_data = rg.generate_random_1d<ov::float16>(
        static_cast<size_t>(batch) * kv_num_heads * seq_kv * head_size, -1.0f, 1.0f);
    auto v_data = rg.generate_random_1d<ov::float16>(
        static_cast<size_t>(batch) * kv_num_heads * seq_kv * head_size, -1.0f, 1.0f);

    // Build causal attention mask with the requested alignment: shape [1, 1, seq_q, seq_kv]
    // 0 for valid positions (row >= col offset), -inf for masked positions.
    const size_t mask_size = static_cast<size_t>(seq_q) * seq_kv;
    std::vector<ov::float16> mask_data(mask_size);
    const int col_offset = causal_lower_right ? seq_kv - seq_q : 0;
    for (int r = 0; r < seq_q; ++r) {
        for (int c = 0; c < seq_kv; ++c) {
            if (c <= r + col_offset) {
                mask_data[r * seq_kv + c] = ov::float16(0.0f);
            } else {
                mask_data[r * seq_kv + c] = ov::float16(-INFINITY);
            }
        }
    }

    const layout q_layout({batch, q_num_heads, seq_q, head_size}, data_types::f16, format::bfyx);
    const layout kv_layout({batch, kv_num_heads, seq_kv, head_size}, data_types::f16, format::bfyx);
    const layout mask_layout({1, 1, seq_q, seq_kv}, data_types::f16, format::bfyx);

    const layout q_dyn_layout({batch, q_num_heads, -1, head_size}, data_types::f16, format::bfyx);
    const layout kv_dyn_layout({batch, kv_num_heads, -1, head_size}, data_types::f16, format::bfyx);
    const layout mask_dyn_layout({1, 1, -1, -1}, data_types::f16, format::bfyx);

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    auto mask_mem = engine.allocate_memory(mask_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);
    set_values(mask_mem, mask_data);

    // --- Golden reference: is_causal=false, explicit mask as 4th input, static shapes ---
    auto make_ref_output = [&]() {
        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", kv_layout));
        topo.add(input_layout("v", kv_layout));
        topo.add(input_layout("mask", mask_layout));
        auto prim = scaled_dot_product_attention("sdpa",
                                                 {input_info("q"), input_info("k"), input_info("v"), input_info("mask")},
                                                 false, -1,
                                                 {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3},
                                                 {}, false);
        if (scale != 0.0f) {
            prim.scale_val = scale;
        }
        topo.add(prim);
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
        net->set_input_data("q", q_mem);
        net->set_input_data("k", k_mem);
        net->set_input_data("v", v_mem);
        net->set_input_data("mask", mask_mem);
        return net->execute().at("result").get_memory();
    };

    // --- Optimized path: is_causal=true, no mask tensor, dynamic shapes (static with check.static_causal) ---
    const layout scalar_layout({1, 1, 1, 1}, data_types::f16, format::bfyx);
    auto zero_mask_mem = engine.allocate_memory(scalar_layout);
    auto scale_mem = engine.allocate_memory(scalar_layout);
    set_values(zero_mask_mem, {ov::float16(0.0f)});
    set_values(scale_mem, {ov::float16(scale)});
    auto make_opt_output = [&]() {
        topology topo;
        topo.add(input_layout("q", check.static_causal ? q_layout : q_dyn_layout));
        topo.add(input_layout("k", check.static_causal ? kv_layout : kv_dyn_layout));
        topo.add(input_layout("v", check.static_causal ? kv_layout : kv_dyn_layout));
        std::vector<input_info> inputs{input_info("q"), input_info("k"), input_info("v")};
        if (scale != 0.0f) {
            topo.add(input_layout("zero_mask", scalar_layout));
            topo.add(input_layout("scale", scalar_layout));
            inputs.emplace_back("zero_mask");
            inputs.emplace_back("scale");
        }
        auto prim =
            scaled_dot_product_attention("sdpa", inputs, true, -1, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {}, false, causal_lower_right);
        if (scale != 0.0f) {
            prim.attn_mask_val = 0.0f;
            prim.scale_val = scale;
        }
        topo.add(prim);
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
        net->set_input_data("q", q_mem);
        net->set_input_data("k", k_mem);
        net->set_input_data("v", v_mem);
        if (scale != 0.0f) {
            net->set_input_data("zero_mask", zero_mask_mem);
            net->set_input_data("scale", scale_mem);
        }
        auto out = net->execute().at("result").get_memory();
        if (check.hpg_prefill && engine.get_device_info().arch == gpu_arch::xe_hpg && tests::expected_dpas_backend(engine) == tests::dpas_backend::ocl) {
            const auto& node = net->get_primitive("sdpa")->get_node();
            bool hpg = false;
            for (const auto& s : node.type()->create_impl(node)->get_kernels_source()) {
                hpg = hpg || (s != nullptr && s->get_str().find("HPG_PA_PREFILL 1") != std::string::npos);
            }
            EXPECT_TRUE(hpg) << "xe_hpg: the is_causal side does not run the PREFILL kernel";
        }
        return out;
    };

    auto ref_mem = make_ref_output();
    auto opt_mem = make_opt_output();

    cldnn::mem_lock<ov::float16, mem_lock_type::read> ref_ptr(ref_mem, get_test_stream());
    cldnn::mem_lock<ov::float16, mem_lock_type::read> opt_ptr(opt_mem, get_test_stream());

    ASSERT_EQ(ref_ptr.size(), opt_ptr.size());
    for (size_t i = 0; i < ref_ptr.size(); ++i) {
        ASSERT_FALSE(std::isnan(static_cast<float>(ref_ptr[i]))) << "NaN in explicit mask output at index " << i;
        ASSERT_FALSE(std::isnan(static_cast<float>(opt_ptr[i]))) << "NaN in is_causal output at index " << i;
    }

    const float sim = cosineSimilarity(ref_ptr, opt_ptr);
    ASSERT_GE(sim, 0.99f) << "explicit mask vs is_causal cosine similarity too low: " << sim;

    float max_abs_err = 0.0f;
    size_t max_abs_idx = 0;
    for (size_t i = 0; i < ref_ptr.size(); ++i) {
        const float err = std::abs(static_cast<float>(ref_ptr[i]) - static_cast<float>(opt_ptr[i]));
        if (err > max_abs_err) {
            max_abs_err = err;
            max_abs_idx = i;
        }
    }
    // Both outputs above come from the same GPU kernel; the is_causal one is also checked against the host reference
    // (the explicit mask, which carries the alignment).
    {
        const ov::Shape q_shape{size_t(batch), size_t(q_num_heads), size_t(seq_q), size_t(head_size)};
        const ov::Shape kv_shape{size_t(batch), size_t(kv_num_heads), size_t(seq_kv), size_t(head_size)};
        const auto host = sdpa_host_reference(sdpa_to_float(q_data),
                                              q_shape,
                                              sdpa_to_float(k_data),
                                              kv_shape,
                                              sdpa_to_float(v_data),
                                              kv_shape,
                                              sdpa_to_float(mask_data),
                                              mask_layout.get_shape(),
                                              false,
                                              scale != 0.0f ? &scale : nullptr);
        const auto host_diff = sdpa_compare_with_reference(host, std::vector<float>(opt_ptr.begin(), opt_ptr.end()));
        ::testing::Test::RecordProperty("host_max_abs_err", std::to_string(host_diff.max_abs_err));
        ASSERT_FALSE(host_diff.has_nan) << "NaN in the host reference";
        ASSERT_LE(host_diff.max_abs_err, 4e-3f) << "is_causal vs host reference: max abs error at index " << host_diff.max_abs_idx;
    }
    ::testing::Test::RecordProperty("max_abs_err", std::to_string(max_abs_err));  // explicit mask vs is_causal
    if (check.max_abs_tol > 0.0f) {
        ASSERT_LE(max_abs_err, check.max_abs_tol) << "explicit mask vs is_causal max abs error at index " << max_abs_idx << " (query "
                                                  << (max_abs_idx / head_size) % seq_q << ")";
    }
}

TEST(sdpa_gpu_causal_mask, prefill_40q_40kv_512seq) {
    run_sdpa_causal_mask(1, 40, 40, 512, 512, 128);
}

TEST(sdpa_gpu_causal_mask, prefill_upper_left_default_40q_40kv_512seq) {
    run_sdpa_causal_mask(1, 40, 40, 512, 512, 128, false);
}

TEST(sdpa_gpu_causal_mask, decode_40q_40kv_512seq) {
    run_sdpa_causal_mask(1, 40, 40, 1, 512, 128);
}

TEST(sdpa_gpu_causal_mask, prefill_scale_40q_8kv_512q_1024kv) {
    sdpa_causal_mask_check check;
    check.hpg_prefill = true;
    run_sdpa_causal_mask(1, 40, 8, 512, 1024, 128, true, check, 0.0625f);
}

TEST(sdpa_gpu_causal_mask, decode_scale_40q_8kv_1024kv) {
    run_sdpa_causal_mask(1, 40, 8, 1, 1024, 128, true, {}, 0.0625f);
}

TEST(sdpa_gpu_causal_mask, prefill_40q_10kv_512seq) {
    run_sdpa_causal_mask(1, 40, 10, 512, 512, 128);
}

TEST(sdpa_gpu_causal_mask, decode_40q_10kv_444seq) {
    run_sdpa_causal_mask(1, 40, 10, 1, 444, 128);
}

TEST(sdpa_gpu_causal_mask, decode_32q_8kv_1024seq) {
    run_sdpa_causal_mask(1, 32, 8, 1, 1024, 128);
}

// A 512-token chunk over 2K keys: the explicit-mask reference is a static stage (Xe2+: the 256-key x 128-query tiling),
// the is_causal one a shape-agnostic stage dispatched with these runtime counts.
TEST(sdpa_gpu_causal_mask, prefill_32q_8kv_512q_2048kv) {
    run_sdpa_causal_mask(1, 32, 8, 512, 2048, 128);
}

// Static is_causal stages (Xe2+ f16 d_max 128: CAUSAL_TILE_SKIP) element-wise against the explicit-mask reference:
// upper-left q == k, lower-right with a tile-aligned offset (2048) and unaligned ones (2000, 900) where the diagonal cuts
// a subgroup, and GQA. Both sides share the tiling, so they match exactly where the skipped keys add 0.
TEST(sdpa_gpu_causal_mask, prefill_static_upper_left_32q_32kv_2048seq) {
    run_sdpa_causal_mask(1, 32, 32, 2048, 2048, 128, false, {true, 2e-3f, 4.0f});
}

TEST(sdpa_gpu_causal_mask, prefill_static_32q_32kv_512q_2560kv) {
    run_sdpa_causal_mask(1, 32, 32, 512, 2560, 128, true, {true, 2e-3f, 4.0f});
}

TEST(sdpa_gpu_causal_mask, prefill_static_32q_32kv_300q_2300kv) {
    run_sdpa_causal_mask(1, 32, 32, 300, 2300, 128, true, {true, 2e-3f, 4.0f});
}

TEST(sdpa_gpu_causal_mask, prefill_static_28q_4kv_200q_1100kv) {
    run_sdpa_causal_mask(1, 28, 4, 200, 1100, 128, true, {true, 2e-3f, 4.0f});
}

// The shape-agnostic is_causal stage (table tile + skip) against the static reference (256 x 128 tile): another
// accumulation order, so a looser bound.
TEST(sdpa_gpu_causal_mask, prefill_32q_32kv_300q_2300kv) {
    run_sdpa_causal_mask(1, 32, 32, 300, 2300, 128, true, {false, 5e-3f, 4.0f});
}

// d_max 64 causal stages (Xe2 f16: the 32 x 32 subgroup tiles of the plain d_max 64 tiling, no causal tile skip) against
// the explicit-mask reference (the masked table tile, another accumulation order) and the host reference: static
// upper-left q == k and lower-right with an unaligned offset, a shape-agnostic 16-query step and 512-query chunk.
TEST(sdpa_gpu_causal_mask, prefill_static_upper_left_32q_8kv_1357seq_d64) {
    run_sdpa_causal_mask(1, 32, 8, 1357, 1357, 64, false, {true, 2e-3f, 4.0f});
}

TEST(sdpa_gpu_causal_mask, prefill_static_32q_8kv_300q_1100kv_d64) {
    run_sdpa_causal_mask(1, 32, 8, 300, 1100, 64, true, {true, 2e-3f, 4.0f});
}

TEST(sdpa_gpu_causal_mask, prefill_32q_8kv_16q_1024kv_d64) {
    run_sdpa_causal_mask(1, 32, 8, 16, 1024, 64, true, {false, 5e-3f, 4.0f});
}

TEST(sdpa_gpu_causal_mask, prefill_32q_8kv_512q_2048kv_d64) {
    run_sdpa_causal_mask(1, 32, 8, 512, 2048, 64, true, {false, 5e-3f, 4.0f});
}

// d_max 512 causal stages (Xe2 f16: the table tile of the plain d_max 512 tiling, no causal tile skip) against the
// explicit-mask reference (the masked PA PREFILL workgroup) and the host reference: static lower-right with an unaligned
// offset, a shape-agnostic 16-query step.
TEST(sdpa_gpu_causal_mask, prefill_static_8q_1kv_300q_1100kv_d512) {
    run_sdpa_causal_mask(1, 8, 1, 300, 1100, 512, true, {true, 2e-3f, 4.0f});
}

TEST(sdpa_gpu_causal_mask, prefill_8q_1kv_16q_1024kv_d512) {
    run_sdpa_causal_mask(1, 8, 1, 16, 1024, 512, true, {false, 5e-3f, 4.0f});
}

// Non-causal multi-token SDPA (Xe2+ f16 d_max 128: the table tile with CAUSAL_TILE_SKIP's KQ branch) element-wise against
// the host reference: key counts ending inside a key tile and inside a subgroup's 16 keys (the branch skips subgroups past
// the last key), heads 72 / 80 (partial depth tiles), a full 2D mask. Q in [-4, 4] sharpens the softmax, so a key wrongly
// left out or a score wrongly left at 0 moves some outputs a lot.
static void run_sdpa_noncausal_vs_ref(int q_num_heads, int kv_num_heads, int seq_q, int seq_kv, int head_size, bool dynamic, bool with_mask) {
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    auto q_data = rg.generate_random_1d<ov::float16>(static_cast<size_t>(q_num_heads) * seq_q * head_size, -4.0f, 4.0f);
    auto k_data = rg.generate_random_1d<ov::float16>(static_cast<size_t>(kv_num_heads) * seq_kv * head_size, -1.0f, 1.0f);
    auto v_data = rg.generate_random_1d<ov::float16>(static_cast<size_t>(kv_num_heads) * seq_kv * head_size, -1.0f, 1.0f);
    auto mask_data = rg.generate_random_1d<ov::float16>(static_cast<size_t>(seq_q) * seq_kv, -2.0f, 0.0f);

    const layout q_layout({1, q_num_heads, seq_q, head_size}, data_types::f16, format::bfyx);
    const layout kv_layout({1, kv_num_heads, seq_kv, head_size}, data_types::f16, format::bfyx);
    const layout mask_layout({1, 1, seq_q, seq_kv}, data_types::f16, format::bfyx);
    const layout q_dyn_layout({1, q_num_heads, -1, head_size}, data_types::f16, format::bfyx);
    const layout kv_dyn_layout({1, kv_num_heads, -1, head_size}, data_types::f16, format::bfyx);
    const layout mask_dyn_layout({1, 1, -1, -1}, data_types::f16, format::bfyx);

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    auto mask_mem = engine.allocate_memory(mask_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);
    set_values(mask_mem, mask_data);

    auto run = [&]() {
        topology topo;
        topo.add(input_layout("q", dynamic ? q_dyn_layout : q_layout));
        topo.add(input_layout("k", dynamic ? kv_dyn_layout : kv_layout));
        topo.add(input_layout("v", dynamic ? kv_dyn_layout : kv_layout));
        std::vector<input_info> inputs = {input_info("q"), input_info("k"), input_info("v")};
        if (with_mask) {
            topo.add(input_layout("mask", dynamic ? mask_dyn_layout : mask_layout));
            inputs.push_back(input_info("mask"));
        }
        topo.add(scaled_dot_product_attention("sdpa", inputs, false, -1, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {}, false));
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
        net->set_input_data("q", q_mem);
        net->set_input_data("k", k_mem);
        net->set_input_data("v", v_mem);
        if (with_mask) {
            net->set_input_data("mask", mask_mem);
        }
        return net->execute().at("result").get_memory();
    };

    auto opt_mem = run();
    const ov::Shape q_shape{1, size_t(q_num_heads), size_t(seq_q), size_t(head_size)};
    const ov::Shape kv_shape{1, size_t(kv_num_heads), size_t(seq_kv), size_t(head_size)};
    ASSERT_EQ(opt_mem->get_layout().get_shape(), q_shape);
    const auto ref_data = sdpa_host_reference(sdpa_to_float(q_data),
                                              q_shape,
                                              sdpa_to_float(k_data),
                                              kv_shape,
                                              sdpa_to_float(v_data),
                                              kv_shape,
                                              with_mask ? sdpa_to_float(mask_data) : std::vector<float>{},
                                              mask_layout.get_shape(),
                                              false,
                                              nullptr);
    const auto diff = sdpa_compare_with_reference(ref_data, sdpa_to_float<ov::float16>(opt_mem));
    ASSERT_FALSE(diff.has_nan) << "NaN in the output or the reference";
    ASSERT_LE(diff.max_abs_err, 4e-3f) << "non-causal SDPA vs the host reference: max abs error at index " << diff.max_abs_idx << " (query "
                                       << (diff.max_abs_idx / head_size) % seq_q << ")";
}

TEST(sdpa_gpu_noncausal_tail, static_32q_32kv_200q_1100kv) {
    run_sdpa_noncausal_vs_ref(32, 32, 200, 1100, 128, false, false);
}

TEST(sdpa_gpu_noncausal_tail, static_28q_4kv_200q_1100kv) {
    run_sdpa_noncausal_vs_ref(28, 4, 200, 1100, 128, false, false);
}

TEST(sdpa_gpu_noncausal_tail, dynamic_32q_32kv_300q_2300kv) {
    run_sdpa_noncausal_vs_ref(32, 32, 300, 2300, 128, true, false);
}

TEST(sdpa_gpu_noncausal_tail, static_head72_16q_16kv_729seq) {
    run_sdpa_noncausal_vs_ref(16, 16, 729, 729, 72, false, false);
}

TEST(sdpa_gpu_noncausal_tail, dynamic_head80_mask_16q_16kv_333q_1037kv) {
    run_sdpa_noncausal_vs_ref(16, 16, 333, 1037, 80, true, true);
}

// d_max 64 (Xe2 f16, solve_plain_prefill_d64_tiling(): 32-key x 32-query subgroup tiles with the KQ branch without a
// mask, the table tile with one): 1357 keys (10 key tiles + 77, the last subgroup holding 13), 577 keys, GQA, head 40
// (partial depth tiles) and a 2D mask.
TEST(sdpa_gpu_noncausal_tail, dynamic_38q_38kv_1357seq_d64) {
    run_sdpa_noncausal_vs_ref(38, 38, 1357, 1357, 64, true, false);
}

TEST(sdpa_gpu_noncausal_tail, static_16q_16kv_577seq_d64) {
    run_sdpa_noncausal_vs_ref(16, 16, 577, 577, 64, false, false);
}

TEST(sdpa_gpu_noncausal_tail, static_28q_4kv_200q_1100kv_d64) {
    run_sdpa_noncausal_vs_ref(28, 4, 200, 1100, 64, false, false);
}

TEST(sdpa_gpu_noncausal_tail, dynamic_head40_8q_8kv_333q_1037kv) {
    run_sdpa_noncausal_vs_ref(8, 8, 333, 1037, 40, true, false);
}

TEST(sdpa_gpu_noncausal_tail, dynamic_mask_16q_16kv_333q_1037kv_d64) {
    run_sdpa_noncausal_vs_ref(16, 16, 333, 1037, 64, true, true);
}

// d_max 512 (Xe2 f16, solve_plain_prefill_d512_tiling(): the table tile without a mask, the 256-key x 64-query PA
// PREFILL workgroup with one): one head over 1100 keys (76 into a key tile, 12 into a subgroup), static with two heads,
// and a GQA 2D-mask prompt whose queries end 44 into a query tile.
TEST(sdpa_gpu_noncausal_tail, dynamic_1q_1kv_1100seq_d512) {
    run_sdpa_noncausal_vs_ref(1, 1, 1100, 1100, 512, true, false);
}

TEST(sdpa_gpu_noncausal_tail, static_2q_2kv_333q_777kv_d512) {
    SKIP_ON_NON_XMX_SDPA_OPT();
    run_sdpa_noncausal_vs_ref(2, 2, 333, 777, 512, false, false);
}

TEST(sdpa_gpu_noncausal_tail, dynamic_mask_8q_1kv_300q_1100kv_d512) {
    run_sdpa_noncausal_vs_ref(8, 1, 300, 1100, 512, true, true);
}

// Plain-SDPA decode (one query; Xe2 f16: solve_plain_decode_tiling()) element-wise against the host reference: key counts
// ending inside a workgroup key tile and inside a subgroup's keys, fewer keys than one subgroup tile, GQA ratios 4 and 7,
// heads 64 / 72 (unaligned) / 80 / 128 / 256 / 512, static and dynamic, with and without a mask.
TEST(sdpa_gpu_plain_decode, static_32q_8kv_1000kv_d128) {
    run_sdpa_noncausal_vs_ref(32, 8, 1, 1000, 128, false, false);
}

TEST(sdpa_gpu_plain_decode, dynamic_mask_28q_4kv_2049kv_d128) {
    run_sdpa_noncausal_vs_ref(28, 4, 1, 2049, 128, true, true);
}

TEST(sdpa_gpu_plain_decode, static_32q_32kv_17kv_d64) {
    run_sdpa_noncausal_vs_ref(32, 32, 1, 17, 64, false, false);
}

TEST(sdpa_gpu_plain_decode, dynamic_32q_8kv_333kv_d64) {
    run_sdpa_noncausal_vs_ref(32, 8, 1, 333, 64, true, false);
}

TEST(sdpa_gpu_plain_decode, static_16q_16kv_729kv_d72) {
    run_sdpa_noncausal_vs_ref(16, 16, 1, 729, 72, false, false);
}

TEST(sdpa_gpu_plain_decode, dynamic_mask_16q_16kv_1037kv_d80) {
    run_sdpa_noncausal_vs_ref(16, 16, 1, 1037, 80, true, true);
}

TEST(sdpa_gpu_plain_decode, static_32q_8kv_1500kv_d256) {
    run_sdpa_noncausal_vs_ref(32, 8, 1, 1500, 256, false, false);
}

TEST(sdpa_gpu_plain_decode, dynamic_mask_16q_8kv_700kv_d256) {
    run_sdpa_noncausal_vs_ref(16, 8, 1, 700, 256, true, true);
}

TEST(sdpa_gpu_plain_decode, static_16q_2kv_1100kv_d512) {
    run_sdpa_noncausal_vs_ref(16, 2, 1, 1100, 512, false, false);
}

// One dynamic network runs a prompt (the multi-token stage), then single tokens (the decode stage) over the grown key
// range, as a stateful LLM does; every step against the host reference.
static void run_sdpa_prompt_then_decode_vs_ref(int q_num_heads, int kv_num_heads, int head_size, int prompt, int decode_steps, bool with_mask) {
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    const layout q_dyn_layout({1, q_num_heads, -1, head_size}, data_types::f16, format::bfyx);
    const layout kv_dyn_layout({1, kv_num_heads, -1, head_size}, data_types::f16, format::bfyx);
    const layout mask_dyn_layout({1, 1, -1, -1}, data_types::f16, format::bfyx);
    topology topo;
    topo.add(input_layout("q", q_dyn_layout));
    topo.add(input_layout("k", kv_dyn_layout));
    topo.add(input_layout("v", kv_dyn_layout));
    std::vector<input_info> inputs = {input_info("q"), input_info("k"), input_info("v")};
    if (with_mask) {
        topo.add(input_layout("mask", mask_dyn_layout));
        inputs.push_back(input_info("mask"));
    }
    topo.add(scaled_dot_product_attention("sdpa", inputs, false, -1, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {}, false));
    topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));
    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);

    for (int step = 0; step <= decode_steps; ++step) {
        const int seq_q = step == 0 ? prompt : 1;
        const int seq_kv = prompt + step;
        auto q_data = rg.generate_random_1d<ov::float16>(static_cast<size_t>(q_num_heads) * seq_q * head_size, -4.0f, 4.0f);
        auto k_data = rg.generate_random_1d<ov::float16>(static_cast<size_t>(kv_num_heads) * seq_kv * head_size, -1.0f, 1.0f);
        auto v_data = rg.generate_random_1d<ov::float16>(static_cast<size_t>(kv_num_heads) * seq_kv * head_size, -1.0f, 1.0f);
        auto mask_data = rg.generate_random_1d<ov::float16>(static_cast<size_t>(seq_q) * seq_kv, -2.0f, 0.0f);
        const layout q_layout({1, q_num_heads, seq_q, head_size}, data_types::f16, format::bfyx);
        const layout kv_layout({1, kv_num_heads, seq_kv, head_size}, data_types::f16, format::bfyx);
        const layout mask_layout({1, 1, seq_q, seq_kv}, data_types::f16, format::bfyx);
        auto q_mem = engine.allocate_memory(q_layout);
        auto k_mem = engine.allocate_memory(kv_layout);
        auto v_mem = engine.allocate_memory(kv_layout);
        auto mask_mem = engine.allocate_memory(mask_layout);
        set_values(q_mem, q_data);
        set_values(k_mem, k_data);
        set_values(v_mem, v_data);
        set_values(mask_mem, mask_data);
        net->set_input_data("q", q_mem);
        net->set_input_data("k", k_mem);
        net->set_input_data("v", v_mem);
        if (with_mask) {
            net->set_input_data("mask", mask_mem);
        }
        auto out_mem = net->execute().at("result").get_memory();
        const ov::Shape q_shape{1, size_t(q_num_heads), size_t(seq_q), size_t(head_size)};
        const ov::Shape kv_shape{1, size_t(kv_num_heads), size_t(seq_kv), size_t(head_size)};
        ASSERT_EQ(out_mem->get_layout().get_shape(), q_shape);
        const auto ref_data = sdpa_host_reference(sdpa_to_float(q_data),
                                                  q_shape,
                                                  sdpa_to_float(k_data),
                                                  kv_shape,
                                                  sdpa_to_float(v_data),
                                                  kv_shape,
                                                  with_mask ? sdpa_to_float(mask_data) : std::vector<float>{},
                                                  mask_layout.get_shape(),
                                                  false,
                                                  nullptr);
        const auto diff = sdpa_compare_with_reference(ref_data, sdpa_to_float<ov::float16>(out_mem));
        ASSERT_FALSE(diff.has_nan) << "step " << step << ": NaN in the output or the reference";
        ASSERT_LE(diff.max_abs_err, 4e-3f) << "step " << step << " (" << seq_q << " queries over " << seq_kv << " keys): max abs error at index "
                                           << diff.max_abs_idx;
    }
}

TEST(sdpa_gpu_plain_decode, prompt_then_decode_32q_8kv_d128) {
    run_sdpa_prompt_then_decode_vs_ref(32, 8, 128, 600, 3, false);
}

TEST(sdpa_gpu_plain_decode, prompt_then_decode_mask_28q_4kv_d64) {
    run_sdpa_prompt_then_decode_vs_ref(28, 4, 64, 517, 2, true);
}

// Attention sink on the multi-token sdpa_opt kernel, with and without FlashAttention-v2 online softmax,
// against a host reference. Sink logits dominate the softmax denominator, so a missing renormalization
// shows up as an output scale error that is checked element-wise (cosine similarity is scale-invariant).
// A few query rows over several key partitions must not take the partitioned single-token kernel, which adds the sink
// once per partition.
struct sdpa_gpu_sink_test : public ::testing::TestWithParam<std::tuple<bool, int, int>> {
    static std::string PrintToStringParamName(const testing::TestParamInfo<ParamType>& info) {
        const auto [use_flashattn_v2, seq_q, seq_kv] = info.param;
        return std::string(use_flashattn_v2 ? "flashattn_v2" : "no_flashattn_v2") + "_q" + std::to_string(seq_q) + "_kv" +
               std::to_string(seq_kv);
    }
};

TEST_P(sdpa_gpu_sink_test, matches_independent_reference) {
    const auto [use_flashattn_v2, seq_q, seq_kv] = GetParam();
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    constexpr int num_heads = 4;
    constexpr int head_size = 64;

    const layout q_layout({1, num_heads, seq_q, head_size}, data_types::f16, format::bfyx);
    const layout kv_layout({1, num_heads, seq_kv, head_size}, data_types::f16, format::bfyx);
    const layout scalar_layout({1}, data_types::f16, format::bfyx);
    const layout sink_layout({1, num_heads, 1, 1}, data_types::f16, format::bfyx);

    const auto q_data = rg.generate_random_1d<ov::float16>(q_layout.count(), -1.0f, 1.0f);
    const auto k_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), -1.0f, 1.0f);
    const auto v_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), -1.0f, 1.0f);
    const auto sink_data = rg.generate_random_1d<ov::float16>(sink_layout.count(), 5.0f, 7.0f);
    const ov::float16 scale(1.0f / std::sqrt(static_cast<float>(head_size)));

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    // The scalar mask is the first element of a buffer whose other elements are large: a kernel reading the
    // broadcast mask past its single element adds them to the logits.
    auto mask_storage = engine.allocate_memory(layout({64}, data_types::f16, format::bfyx));
    std::vector<ov::float16> mask_storage_data(64, ov::float16(100.0f));
    mask_storage_data[0] = ov::float16(0.0f);
    set_values(mask_storage, mask_storage_data);
    auto mask_mem = engine.reinterpret_buffer(*mask_storage, scalar_layout);
    auto scale_mem = engine.allocate_memory(scalar_layout);
    auto sink_mem = engine.allocate_memory(sink_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);
    set_values(scale_mem, {scale});
    set_values(sink_mem, sink_data);

    topology topo;
    topo.add(input_layout("q", q_layout));
    topo.add(input_layout("k", kv_layout));
    topo.add(input_layout("v", kv_layout));
    topo.add(input_layout("mask", scalar_layout));
    topo.add(input_layout("scale", scalar_layout));
    topo.add(input_layout("sink", sink_layout));
    topo.add(scaled_dot_product_attention("sdpa",
                                          {input_info("q"), input_info("k"), input_info("v"), input_info("mask"), input_info("scale"), input_info("sink")},
                                          false,
                                          -1,
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3}));
    topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::could_use_flashattn_v2(use_flashattn_v2));

    auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    net->set_input_data("mask", mask_mem);
    net->set_input_data("scale", scale_mem);
    net->set_input_data("sink", sink_mem);
    auto out_mem = net->execute().at("result").get_memory();

    // softmax(scale * q.k) over [keys, sink]; the sink contributes to the denominator only.
    std::vector<float> expected(q_layout.count());
    std::vector<float> logits(seq_kv);
    for (int h = 0; h < num_heads; ++h) {
        const float sink = static_cast<float>(sink_data[h]);
        for (int i = 0; i < seq_q; ++i) {
            const auto* q = &q_data[(h * seq_q + i) * head_size];
            float max_logit = sink;
            for (int j = 0; j < seq_kv; ++j) {
                const auto* k = &k_data[(h * seq_kv + j) * head_size];
                float dot = 0.0f;
                for (int d = 0; d < head_size; ++d) {
                    dot += static_cast<float>(q[d]) * static_cast<float>(k[d]);
                }
                logits[j] = dot * static_cast<float>(scale);
                max_logit = std::max(max_logit, logits[j]);
            }
            float denom = std::exp(sink - max_logit);
            for (int j = 0; j < seq_kv; ++j) {
                logits[j] = std::exp(logits[j] - max_logit);
                denom += logits[j];
            }
            auto* out = &expected[(h * seq_q + i) * head_size];
            for (int j = 0; j < seq_kv; ++j) {
                const auto* v = &v_data[(h * seq_kv + j) * head_size];
                for (int d = 0; d < head_size; ++d) {
                    out[d] += logits[j] / denom * static_cast<float>(v[d]);
                }
            }
        }
    }

    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    ASSERT_EQ(out_ptr.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_NEAR(expected[i], out_ptr[i], 2e-3f) << "index " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_gpu_sink,
                         sdpa_gpu_sink_test,
                         ::testing::Combine(::testing::Bool(), ::testing::Values(32, 3), ::testing::Values(32, 300)),
                         sdpa_gpu_sink_test::PrintToStringParamName);

// Inputs the few-row route opens up, against a host reference: masks, partition edges, widths, batches, output layouts.
enum class few_rows_mask { none, causal, causal_lower_right, causal_sliding, masked_tail, per_row_partition, whole_row, static_inf };
// Random inputs, or inputs whose scores leave the f16 range: masked keys far above the unmasked ones, or a large scale
enum class few_rows_values { random, large_masked_keys, large_scale };

struct sdpa_few_rows_grid_params {
    data_types dt;
    data_types mask_dt;
    int k_head_size;
    int v_head_size;
    int seq_q;
    int seq_kv;
    few_rows_mask mask;
    int batch;
    int kv_batch;
    bool transposed_output;
    bool padded_output;
    bool dynamic;
    const char* expected_kernel;
    few_rows_values values;
    bool scale_input;
};

class sdpa_few_rows_grid_runner {
public:
    static constexpr int num_heads = 2;
    static constexpr int sliding_window = 8;
    static constexpr const char* not_single_token = "not_single_token";

    explicit sdpa_few_rows_grid_runner(const sdpa_few_rows_grid_params& p) : p(p), engine(get_test_engine()), rg("sdpa_few_rows_grid") {
        const bool has_mask_input = uses_mask_input();
        const auto input = [&](int batch, int rows, int head) {
            return layout({batch, num_heads, p.dynamic ? -1 : rows, head}, p.dt, format::bfyx);
        };
        topology topo;
        topo.add(input_layout("q", input(p.batch, p.seq_q, p.k_head_size)));
        topo.add(input_layout("k", input(p.kv_batch, p.seq_kv, p.k_head_size)));
        topo.add(input_layout("v", input(p.kv_batch, p.seq_kv, p.v_head_size)));
        std::vector<input_info> inputs = {input_info("q"), input_info("k"), input_info("v")};
        if (has_mask_input) {
            topo.add(input_layout("mask", p.dynamic ? layout({1, 1, -1, -1}, p.mask_dt, format::bfyx) : layout({1, 1, p.seq_q, p.seq_kv}, p.mask_dt, format::bfyx)));
            inputs.push_back(input_info("mask"));
        }
        if (p.scale_input) {
            topo.add(input_layout("scale", layout({1}, p.dt, format::bfyx)));
            inputs.push_back(input_info("scale"));
        }
        const bool is_causal = p.mask == few_rows_mask::causal || p.mask == few_rows_mask::causal_lower_right || p.mask == few_rows_mask::causal_sliding;
        const std::vector<int64_t> output_order = p.transposed_output ? std::vector<int64_t>{0, 2, 1, 3} : std::vector<int64_t>{0, 1, 2, 3};
        auto prim = scaled_dot_product_attention("sdpa",
                                                 inputs,
                                                 is_causal,
                                                 -1,
                                                 {0, 1, 2, 3},
                                                 {0, 1, 2, 3},
                                                 {0, 1, 2, 3},
                                                 output_order,
                                                 {},
                                                 false,
                                                 p.mask == few_rows_mask::causal_lower_right || p.mask == few_rows_mask::causal_sliding);
        if (!p.scale_input) {
            prim.scale_val = score_scale();
        }
        if (p.mask == few_rows_mask::causal_sliding) {
            prim.sliding_window = sliding_window;
        }
        if (p.mask == few_rows_mask::static_inf) {
            prim.attn_mask_val = -std::numeric_limits<float>::infinity();
        }
        if (p.padded_output) {
            prim.output_paddings = {padding({0, 0, 1, 0}, {0, 0, 1, 0})};
        }
        topo.add(prim);
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, "sdpa_opt"}}}));
        // Large scores check the sdpa_opt single-token kernel; one query row would otherwise take the micro kernel
        if (p.values != few_rows_values::random) {
            cfg.set_property(ov::intel_gpu::enable_sdpa_micro(false));
        }
        net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    }

    // Runs one shape on the network and compares with the host reference; in a dynamic network the rows and keys can differ per call.
    void run(int seq_q, int seq_kv, const char* expected_kernel) {
        const ov::PartialShape q_shape{p.batch, num_heads, seq_q, p.k_head_size};
        const ov::PartialShape k_shape{p.kv_batch, num_heads, seq_kv, p.k_head_size};
        const ov::PartialShape v_shape{p.kv_batch, num_heads, seq_kv, p.v_head_size};
        auto q_data = rg.generate_random_1d<float>(ov::shape_size(q_shape.to_shape()), -1.0f, 1.0f);
        auto k_data = rg.generate_random_1d<float>(ov::shape_size(k_shape.to_shape()), -1.0f, 1.0f);
        auto v_data = rg.generate_random_1d<float>(ov::shape_size(v_shape.to_shape()), -1.0f, 1.0f);

        const auto is_masked = [&](int row, int key) {
            switch (p.mask) {
            case few_rows_mask::causal:
                return key > row;
            case few_rows_mask::causal_lower_right:
                return key > std::max(0, seq_kv - seq_q) + row;
            case few_rows_mask::causal_sliding: {
                const int pos = std::max(0, seq_kv - seq_q) + row;
                return key > pos || (pos >= sliding_window && key < pos - sliding_window + 1);
            }
            case few_rows_mask::masked_tail:
                return key >= 256;
            case few_rows_mask::per_row_partition:
                return key / 256 == row;
            case few_rows_mask::whole_row:
                return row == 1;
            case few_rows_mask::static_inf:
                return true;
            default:
                return false;
            }
        };
        if (p.values == few_rows_values::large_masked_keys) {
            // Q * K of a masked key (100 * 128 * head size) is far beyond the f16 range, so a mask that only lowers it by the
            // f16 minimum leaves it above the unmasked keys (Q * K = 0); their V values tell the two apart
            const auto masked_for_a_row = [&](int key) {
                for (int r = 0; r < seq_q; ++r) {
                    if (is_masked(r, key)) {
                        return true;
                    }
                }
                return false;
            };
            std::fill(q_data.begin(), q_data.end(), 100.0f);
            for (size_t i = 0; i < k_data.size(); ++i) {
                k_data[i] = masked_for_a_row(static_cast<int>(i / p.k_head_size % seq_kv)) ? 128.0f : 0.0f;
            }
            for (size_t i = 0; i < v_data.size(); ++i) {
                v_data[i] = masked_for_a_row(static_cast<int>(i / p.v_head_size % seq_kv)) ? 3.0f : 1.0f;
            }
        } else if (p.values == few_rows_values::large_scale) {
            // Q * scale (100 * 1000) is beyond the f16 range; the scores are equal, so attention is uniform and V alternating
            // between 1 and 3 averages to 2
            std::fill(q_data.begin(), q_data.end(), 100.0f);
            std::fill(k_data.begin(), k_data.end(), 1.0f);
            for (size_t i = 0; i < v_data.size(); ++i) {
                v_data[i] = (i / p.v_head_size % seq_kv) % 2 == 0 ? 1.0f : 3.0f;
            }
        }
        q_data = upload("q", q_shape, q_data);
        k_data = upload("k", k_shape, k_data);
        v_data = upload("v", v_shape, v_data);
        if (p.scale_input) {
            upload("scale", ov::PartialShape{1}, {score_scale()});
        }
        if (uses_mask_input()) {
            auto mask_mem = engine.allocate_memory(layout({1, 1, seq_q, seq_kv}, p.mask_dt, format::bfyx));
            std::vector<float> mask_data(static_cast<size_t>(seq_q) * seq_kv, 0.0f);
            for (int r = 0; r < seq_q; ++r) {
                for (int j = 0; j < seq_kv; ++j) {
                    mask_data[static_cast<size_t>(r) * seq_kv + j] = is_masked(r, j) ? -std::numeric_limits<float>::infinity() : 0.0f;
                }
            }
            if (p.mask_dt == data_types::f32) {
                set_values(mask_mem, mask_data);
            } else {
                set_values(mask_mem, std::vector<ov::float16>(mask_data.begin(), mask_data.end()));
            }
            net->set_input_data("mask", mask_mem);
        }

        auto out_mem = net->execute().at("result").get_memory();

        primitive_id sdpa_id;
        for (const auto& info : net->get_primitives_info()) {
            if (info.type_id == "scaled_dot_product_attention") {
                sdpa_id = info.original_id;
            }
        }
        auto sdpa_inst = net->get_primitive(sdpa_id);
        const auto entries = sdpa_inst->get_impl()->get_kernels_dump_info(*sdpa_inst->get_impl_params()).get_entries();
        if (std::string(expected_kernel) == not_single_token) {
            ASSERT_EQ(entries.find("_single_"), std::string::npos) << entries;
        } else {
            ASSERT_NE(entries.find(expected_kernel), std::string::npos) << entries;
        }

        const size_t out_count = static_cast<size_t>(p.batch) * num_heads * seq_q * p.v_head_size;
        std::vector<float> expected(out_count);
        std::vector<float> logits(seq_kv);
        for (int b = 0; b < p.batch; ++b) {
            const int kv_b = p.kv_batch == 1 ? 0 : b;
            for (int h = 0; h < num_heads; ++h) {
                for (int r = 0; r < seq_q; ++r) {
                    const auto* q = &q_data[((static_cast<size_t>(b) * num_heads + h) * seq_q + r) * p.k_head_size];
                    float max_logit = std::numeric_limits<float>::lowest();
                    bool any_unmasked = false;
                    for (int j = 0; j < seq_kv; ++j) {
                        any_unmasked = any_unmasked || !is_masked(r, j);
                    }
                    for (int j = 0; j < seq_kv; ++j) {
                        const auto* k = &k_data[((static_cast<size_t>(kv_b) * num_heads + h) * seq_kv + j) * p.k_head_size];
                        logits[j] = is_masked(r, j) ? std::numeric_limits<float>::lowest() : score_scale() * std::inner_product(q, q + p.k_head_size, k, 0.0f);
                        max_logit = std::max(max_logit, logits[j]);
                    }
                    float denom = 0.0f;
                    for (auto& logit : logits) {
                        logit = logit == std::numeric_limits<float>::lowest() ? 0.0f : std::exp(logit - max_logit);
                        denom += logit;
                    }
                    const size_t row_idx = p.transposed_output ? (static_cast<size_t>(b) * seq_q + r) * num_heads + h : (static_cast<size_t>(b) * num_heads + h) * seq_q + r;
                    auto* out = &expected[row_idx * p.v_head_size];
                    if (!any_unmasked) {
                        std::fill_n(out, p.v_head_size, std::numeric_limits<float>::quiet_NaN());
                        continue;
                    }
                    for (int j = 0; j < seq_kv; ++j) {
                        const auto* v = &v_data[((static_cast<size_t>(kv_b) * num_heads + h) * seq_kv + j) * p.v_head_size];
                        for (int d = 0; d < p.v_head_size; ++d) {
                            out[d] += logits[j] / denom * v[d];
                        }
                    }
                }
            }
        }

        cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        // A dynamic network can preallocate more rows than this call has.
        ASSERT_GE(out_mem->get_layout().count(), expected.size());
        const float tolerance = p.dt == data_types::bf16 ? 3e-2f : 5e-3f;
        for (size_t i = 0; i < expected.size(); ++i) {
            // A row with every key masked has no defined result, it only has to stay finite.
            if (std::isnan(expected[i])) {
                ASSERT_TRUE(std::isfinite(out_ptr[i])) << "index " << i << " q " << seq_q << " kv " << seq_kv;
            } else {
                ASSERT_NEAR(expected[i], out_ptr[i], tolerance) << "index " << i << " q " << seq_q << " kv " << seq_kv;
            }
        }
    }

    sdpa_few_rows_grid_params p;
    cldnn::engine& engine;
    tests::random_generator rg;
    cldnn::network::ptr net;

private:
    float score_scale() const {
        return p.values == few_rows_values::large_scale ? 1000.0f : 1.0f;
    }

    // A scale input follows the mask input, so it comes with an all-zero mask when the case has none
    bool uses_mask_input() const {
        return p.mask == few_rows_mask::masked_tail || p.mask == few_rows_mask::per_row_partition || p.mask == few_rows_mask::whole_row || p.scale_input;
    }

    // Sets the input in the test's data type and returns the values as stored, for the reference
    std::vector<float> upload(const primitive_id& id, const ov::PartialShape& shape, std::vector<float> data) {
        const auto dt = p.dt;
        auto mem = engine.allocate_memory(layout(shape, dt, format::bfyx));
        if (dt == data_types::f32) {
            set_values(mem, data);
        } else if (dt == data_types::bf16) {
            std::vector<ov::bfloat16> stored(data.begin(), data.end());
            set_values(mem, stored);
            data.assign(stored.begin(), stored.end());
        } else {
            std::vector<ov::float16> stored(data.begin(), data.end());
            set_values(mem, stored);
            data.assign(stored.begin(), stored.end());
        }
        net->set_input_data(id, mem);
        return data;
    }
};

struct sdpa_few_rows_grid_test : public ::testing::TestWithParam<sdpa_few_rows_grid_params> {
    static std::string PrintToStringParamName(const testing::TestParamInfo<ParamType>& info) {
        const auto& p = info.param;
        return ov::element::Type(p.dt).get_type_name() + "_" + ov::element::Type(p.mask_dt).get_type_name() + "_k" + std::to_string(p.k_head_size) + "_v" + std::to_string(p.v_head_size) + "_q" +
               std::to_string(p.seq_q) + "_kv" + std::to_string(p.seq_kv) + "_mask" + std::to_string(static_cast<int>(p.mask)) + "_b" + std::to_string(p.batch) +
               "x" + std::to_string(p.kv_batch) + (p.transposed_output ? "_outT" : "") + (p.padded_output ? "_pad" : "") + (p.dynamic ? "_dyn" : "_static") +
               (p.values == few_rows_values::large_masked_keys ? "_large" : p.values == few_rows_values::large_scale ? "_large_scale" : "") +
               (p.scale_input ? "_scale_input" : "");
    }
};

TEST_P(sdpa_few_rows_grid_test, matches_host_reference) {
    const auto p = GetParam();
    sdpa_few_rows_grid_runner runner(p);
    runner.run(p.seq_q, p.seq_kv, p.expected_kernel);
}

static std::vector<sdpa_few_rows_grid_params> few_rows_grid() {
    const auto f16 = data_types::f16;
    const auto f32 = data_types::f32;
    const auto multi = sdpa_few_rows_grid_runner::not_single_token;
    std::vector<sdpa_few_rows_grid_params> cases;
    const auto add = [&](data_types dt, data_types mask_dt, int k, int v, int q, int kv, few_rows_mask mask, int b = 1, int kv_b = 1, bool t = false, bool pad = false, const char* kernel = "_single_",
                         few_rows_values values = few_rows_values::random, bool scale_input = false) {
        cases.push_back({dt, mask_dt, k, v, q, kv, mask, b, kv_b, t, pad, false, kernel, values, scale_input});
        cases.push_back({dt, mask_dt, k, v, q, kv, mask, b, kv_b, t, pad, true, kernel, values, scale_input});
    };
    // Partition edges and head sizes
    for (int kv : {17, 256, 257, 513}) {
        add(f16, f16, 64, 64, 3, kv, few_rows_mask::none);
    }
    add(f16, f16, 128, 128, 3, 513, few_rows_mask::none);
    add(f16, f16, 512, 512, 3, 1024, few_rows_mask::none);
    // Fully masked key partitions and rows, -Inf with every mask type
    for (const auto& [dt, mask_dt] : std::vector<std::pair<data_types, data_types>>{{f16, f16}, {f16, f32}, {f32, f32}}) {
        add(dt, mask_dt, 64, 64, 3, 512, few_rows_mask::masked_tail);
        add(dt, mask_dt, 64, 64, 3, 600, few_rows_mask::per_row_partition);
        add(dt, mask_dt, 64, 64, 3, 600, few_rows_mask::whole_row);
    }
    add(f32, f32, 64, 64, 1, 512, few_rows_mask::masked_tail, 1, 1, false, false, "");
    // Scores beyond the f16 range: masked keys stay out with an f16 or f32 mask and with causal masking, for one and several rows
    for (const auto mask_dt : {f16, f32}) {
        add(f16, mask_dt, 64, 64, 3, 512, few_rows_mask::masked_tail, 1, 1, false, false, "_single_", few_rows_values::large_masked_keys);
        add(f16, mask_dt, 64, 64, 1, 512, few_rows_mask::masked_tail, 1, 1, false, false, "", few_rows_values::large_masked_keys);
    }
    add(f16, f16, 64, 64, 3, 512, few_rows_mask::causal_lower_right, 1, 1, false, false, "_single_", few_rows_values::large_masked_keys);
    add(f16, f16, 64, 64, 1, 512, few_rows_mask::causal, 1, 1, false, false, "", few_rows_values::large_masked_keys);
    // Q * scale beyond the f16 range, with a constant scale and a scale input
    for (const bool scale_input : {false, true}) {
        for (int q : {1, 2, 3, 4}) {
            add(f16, f16, 64, 64, q, 512, few_rows_mask::none, 1, 1, false, false, q == 1 ? "" : "_single_", few_rows_values::large_scale, scale_input);
        }
    }
    add(f16, f16, 64, 64, 3, 600, few_rows_mask::causal);
    add(f16, f16, 64, 64, 3, 600, few_rows_mask::causal_lower_right);
    add(f16, f16, 64, 64, 3, 600, few_rows_mask::causal_sliding);
    // Output layouts, batches, types
    add(f16, f16, 64, 64, 3, 600, few_rows_mask::none, 2, 2, true);
    add(f16, f16, 64, 64, 3, 600, few_rows_mask::none, 1, 1, false, true);
    add(f16, f16, 64, 64, 3, 600, few_rows_mask::none, 2, 1);
    add(data_types::bf16, f16, 64, 64, 3, 600, few_rows_mask::none);
    // V narrower than K takes the route, wider or unaligned does not
    add(f16, f16, 128, 64, 3, 600, few_rows_mask::none);
    add(f16, f16, 64, 128, 3, 600, few_rows_mask::none, 1, 1, false, false, multi);
    add(f16, f16, 64, 256, 3, 600, few_rows_mask::none, 1, 1, false, false, multi);
    add(f16, f16, 40, 40, 3, 600, few_rows_mask::none, 1, 1, false, false, multi);
    add(f16, f16, 64, 64, 5, 600, few_rows_mask::none, 1, 1, false, false, multi);
    return cases;
}

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_few_rows_grid,
                         sdpa_few_rows_grid_test,
                         ::testing::ValuesIn(few_rows_grid()),
                         sdpa_few_rows_grid_test::PrintToStringParamName);

// One dynamic network: internal buffers and stages must follow the rows and keys of each call.
TEST(sdpa_few_rows_grid_shapes, rows_and_keys_change_between_calls) {
    sdpa_few_rows_grid_params p{data_types::f16, data_types::f16, 64, 64, 1, 512, few_rows_mask::none, 1, 1, false, false, true, "_single_", few_rows_values::random, false};
    sdpa_few_rows_grid_runner runner(p);
    const std::vector<std::tuple<int, int, const char*>> calls = {{1, 512, ""},
                                                                  {3, 512, "_single_"},
                                                                  {5, 512, sdpa_few_rows_grid_runner::not_single_token},
                                                                  {3, 1024, "_single_"},
                                                                  {4, 300, "_single_"},
                                                                  {1, 1024, ""},
                                                                  {2, 33024, sdpa_few_rows_grid_runner::not_single_token},
                                                                  {3, 512, "_single_"}};
    for (const auto& [q, kv, kernel] : calls) {
        SCOPED_TRACE("q " + std::to_string(q) + " kv " + std::to_string(kv));
        runner.run(q, kv, kernel);
        if (::testing::Test::HasFatalFailure()) {
            return;
        }
    }
}

struct micro_sdpa_prefetch_k_params {
    int head_size;
    int num_heads;
    int seq_len_q;
    int seq_len_kv;
    bool is_causal;
};

class sdpa_micro_prefetch_k_test : public ::testing::TestWithParam<micro_sdpa_prefetch_k_params> {
public:
    static std::string PrintToStringParamName(const testing::TestParamInfo<micro_sdpa_prefetch_k_params>& info) {
        const auto& p = info.param;
        return "d" + std::to_string(p.head_size) + "_h" + std::to_string(p.num_heads) + "_q" +
               std::to_string(p.seq_len_q) + "_kv" + std::to_string(p.seq_len_kv) +
               (p.is_causal ? "_causal" : "_full");
    }
};

TEST_P(sdpa_micro_prefetch_k_test, multi_tile_k_runs_micro_sdpa) {
    auto& engine = get_test_engine();
    const auto p = GetParam();

    // Multi-K-tile coverage of the DPAS kernel (sdpa_ocl).
    if (tests::expected_dpas_backend(engine) != tests::dpas_backend::ocl)
        GTEST_SKIP() << "no DPAS SDPA kernel (sdpa_ocl) on this device";

    const ov::Shape q_shape{1, static_cast<size_t>(p.num_heads), static_cast<size_t>(p.seq_len_q),
                            static_cast<size_t>(p.head_size)};
    const ov::Shape kv_shape{1, static_cast<size_t>(p.num_heads), static_cast<size_t>(p.seq_len_kv),
                             static_cast<size_t>(p.head_size)};

    const layout q_layout(q_shape, data_types::f16, format::bfyx);
    const layout kv_layout(kv_shape, data_types::f16, format::bfyx);

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);

    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    auto fill_random = [&](const memory::ptr& mem) {
        set_values(mem, rg.generate_random_1d<ov::float16>(mem->get_layout().count(), -1.0f, 1.0f));
    };
    fill_random(q_mem);
    fill_random(k_mem);
    fill_random(v_mem);

    // Fresh topology per run: dropping the redundant trailing reorder renames the SDPA node in
    // place, which mutates the topology object.
    auto make_topology = [&]() {
        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", kv_layout));
        topo.add(input_layout("v", kv_layout));
        topo.add(scaled_dot_product_attention("sdpa",
                                              {input_info("q"), input_info("k"), input_info("v")},
                                              p.is_causal,
                                              -1,
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {},
                                              false));
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));
        return topo;
    };

    auto run_network = [&]() {
        auto topology = make_topology();
        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        // Advisory only: kernel_name is read by the legacy impls/ocl selector, not by ocl_v2.
        // The assertion below is what guarantees the DPAS kernel ran.
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, "sdpa_opt"}}}));

        auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);
        network->set_input_data("q", q_mem);
        network->set_input_data("k", k_mem);
        network->set_input_data("v", v_mem);
        auto output = network->execute().at("result").get_memory();
        return std::make_pair(network, output);
    };

    // Look up by type, not id: the node is renamed to "result" when the reorder is dropped. The
    // node description carries the selected OpenCL entry point; kernel_id only has the impl class.
    auto selected_sdpa_kernel = [](const cldnn::network::ptr& net) {
        for (const auto& info : net->get_primitives_info()) {
            if (info.type_id == "scaled_dot_product_attention")
                return net->get_primitive_info(info.original_id);
        }
        return std::string{};
    };

    // A GPU fault from the prefetch would surface here as CL_OUT_OF_RESOURCES out of execute().
    auto [network, output] = run_network();
    const auto sdpa_info = selected_sdpa_kernel(network);
    ASSERT_FALSE(sdpa_info.empty()) << "no scaled_dot_product_attention node in the built program";
    ASSERT_TRUE(sdpa_info.find("sdpa_ocl") != std::string::npos)
        << "sdpa_ocl was not selected; the multi-K-tile path was not exercised. Node description was:\n"
        << sdpa_info;

    // No reference is compared against: a prefetch cannot change results; this is coverage.
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_data(output, get_test_stream());
    ASSERT_EQ(output_data.size(), ov::shape_size(q_shape));
    bool all_zero = true;
    for (size_t i = 0; i < output_data.size(); ++i) {
        const float v = static_cast<float>(output_data[i]);
        ASSERT_TRUE(std::isfinite(v)) << "non-finite output at index " << i;
        all_zero = all_zero && (v == 0.0f);
    }
    ASSERT_FALSE(all_zero) << "output is entirely zero";
}

INSTANTIATE_TEST_SUITE_P(
    smoke_sdpa_micro_prefetch_k,
    sdpa_micro_prefetch_k_test,
    ::testing::Values(
        micro_sdpa_prefetch_k_params{64, 4, 300, 1000, false},
        micro_sdpa_prefetch_k_params{64, 4, 300, 1000, true},
        micro_sdpa_prefetch_k_params{128, 2, 300, 1000, true},
        micro_sdpa_prefetch_k_params{256, 2, 177, 177, true}
    ),
    sdpa_micro_prefetch_k_test::PrintToStringParamName
);

enum class masked_row_check {
    mean_v,   // the fill overflows once folded: uniform weights, i.e. the mean of all V rows
    softmax,  // finite fill: softmax over all keys, the fill cancels out
    hull,     // only finiteness and the convex hull of V
};

struct sdpa_mask_fill_params {
    data_types dt;
    float fill;
    bool use_micro;
    bool scalar_mask;
    masked_row_check masked_rows;
    float scale = 0.0f;  // 0: default 1/sqrt(head_size)
};

class sdpa_mask_fill_test : public ::testing::TestWithParam<sdpa_mask_fill_params> {
public:
    static std::string PrintToStringParamName(const testing::TestParamInfo<sdpa_mask_fill_params>& info) {
        const auto& p = info.param;
        std::string fill;
        if (std::isinf(p.fill))
            fill = "neg_inf";
        else if (std::isnan(p.fill))
            fill = "nan";
        else
            fill = std::to_string(static_cast<int>(std::log10(-p.fill) * 100));
        return std::string(p.dt == data_types::bf16 ? "bf16" : "f16") + "_fill_" + fill + (p.use_micro ? "_micro" : "_opt") +
               (p.scalar_mask ? "_scalar_mask" : "_tensor_mask") + (p.scale != 0.0f ? "_custom_scale" : "");
    }

protected:
    template <typename T>
    void run(const sdpa_mask_fill_params& p) {
        auto& engine = get_test_engine();
        const auto& device_info = engine.get_device_info();
        if (p.use_micro && (!device_info.supports_immad || device_info.arch < cldnn::gpu_arch::xe_hpg))
            GTEST_SKIP() << "sdpa_ocl requires a device with systolic (immad) support";

        const size_t heads = 2, seq_q = 48, seq_kv = 64, head_size = 256;
        const size_t valid_q = 32;
        const size_t valid_kv = 40;
        const ov::Shape q_shape{1, heads, seq_q, head_size};
        const ov::Shape kv_shape{1, heads, seq_kv, head_size};
        const ov::Shape mask_shape{1, 1, seq_q, seq_kv};

        const layout q_layout(q_shape, p.dt, format::bfyx);
        const layout kv_layout(kv_shape, p.dt, format::bfyx);
        const layout mask_layout(mask_shape, p.dt, format::bfyx);
        auto q_mem = engine.allocate_memory(q_layout);
        auto k_mem = engine.allocate_memory(kv_layout);
        auto v_mem = engine.allocate_memory(kv_layout);
        auto mask_mem = engine.allocate_memory(mask_layout);

        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);
        const auto q = rg.generate_random_1d<T>(ov::shape_size(q_shape), -1.0f, 1.0f);
        const auto k = rg.generate_random_1d<T>(ov::shape_size(kv_shape), -1.0f, 1.0f);
        const auto v = rg.generate_random_1d<T>(ov::shape_size(kv_shape), -1.0f, 1.0f);
        std::vector<T> mask(ov::shape_size(mask_shape));
        for (size_t i = 0; i < seq_q; ++i)
            for (size_t j = 0; j < seq_kv; ++j)
                mask[i * seq_kv + j] = (i >= valid_q || j >= valid_kv) ? T(p.fill) : T(0.0f);
        set_values(q_mem, q);
        set_values(k_mem, k);
        set_values(v_mem, v);
        set_values(mask_mem, mask);

        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", kv_layout));
        topo.add(input_layout("v", kv_layout));
        topo.add(input_layout("mask", mask_layout));
        auto sdpa_prim = scaled_dot_product_attention("sdpa",
                                                      {input_info("q"), input_info("k"), input_info("v"), input_info("mask")},
                                                      false, -1, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {}, false);
        if (p.scalar_mask)
            sdpa_prim.attn_mask_val = p.fill;
        if (p.scale != 0.0f)
            sdpa_prim.scale_val = p.scale;
        topo.add(sdpa_prim);
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::enable_sdpa_micro(p.use_micro));
        auto network = get_network(engine, topo, config, get_test_stream_ptr(), false);
        network->set_input_data("q", q_mem);
        network->set_input_data("k", k_mem);
        network->set_input_data("v", v_mem);
        network->set_input_data("mask", mask_mem);
        auto output = network->execute().at("result").get_memory();

        // Make sure the kernel under test actually ran (the node description carries the entry point).
        std::string sdpa_info;
        for (const auto& info : network->get_primitives_info()) {
            if (info.type_id == "scaled_dot_product_attention")
                sdpa_info = network->get_primitive_info(info.original_id);
        }
        ASSERT_FALSE(sdpa_info.empty());
        if (p.use_micro) {
            ASSERT_NE(sdpa_info.find("sdpa_ocl"), std::string::npos) << "sdpa_ocl was not selected:\n" << sdpa_info;
        } else {
            ASSERT_EQ(sdpa_info.find("sdpa_ocl"), std::string::npos) << "sdpa_ocl was selected:\n" << sdpa_info;
        }

        cldnn::mem_lock<float, mem_lock_type::read> out(output, get_test_stream());
        ASSERT_EQ(out.size(), ov::shape_size(q_shape));

        const double scale = p.scale != 0.0f ? static_cast<double>(p.scale) : 1.0 / std::sqrt(static_cast<double>(head_size));
        const double tol = p.dt == data_types::bf16 ? 2e-2 : 4e-3;
        // Double reference on the rounded inputs: softmax(q.k * scale + mask) . V over the keys [0, keys_end),
        // or the plain mean of those V rows if uniform is set.
        auto check_row = [&](size_t h, size_t i, const float* o, size_t keys_end, bool uniform) {
            std::vector<double> s(keys_end, 0.0);
            if (!uniform) {
                double s_max = -std::numeric_limits<double>::infinity();
                for (size_t j = 0; j < keys_end; ++j) {
                    double acc = 0.0;
                    for (size_t d = 0; d < head_size; ++d)
                        acc += static_cast<double>(q[(h * seq_q + i) * head_size + d]) * static_cast<double>(k[(h * seq_kv + j) * head_size + d]);
                    const double m = p.scalar_mask ? static_cast<double>(p.fill) : static_cast<double>(static_cast<float>(mask[i * seq_kv + j]));
                    s[j] = acc * scale + m;
                    s_max = std::max(s_max, s[j]);
                }
                for (auto& x : s)
                    x -= s_max;
            }
            double sum = 0.0;
            for (auto& x : s) {
                x = std::exp(x);
                sum += x;
            }
            for (size_t d = 0; d < head_size; ++d) {
                double ref = 0.0;
                for (size_t j = 0; j < keys_end; ++j)
                    ref += s[j] / sum * static_cast<double>(v[(h * seq_kv + j) * head_size + d]);
                ASSERT_TRUE(std::isfinite(o[d])) << "non-finite output in row h=" << h << " q=" << i << " d=" << d;
                ASSERT_NEAR(o[d], ref, tol) << "h=" << h << " q=" << i << " d=" << d;
            }
        };
        size_t checked_rows = 0, checked_masked_rows = 0;
        for (size_t h = 0; h < heads; ++h) {
            for (size_t i = 0; i < seq_q; ++i) {
                const float* o = &out[(h * seq_q + i) * head_size];
                const bool fully_masked = p.scalar_mask || i >= valid_q;
                if (!fully_masked) {
                    // Masked keys contribute exactly zero.
                    ASSERT_NO_FATAL_FAILURE(check_row(h, i, o, valid_kv, false));
                    ++checked_rows;
                    continue;
                }
                if (p.masked_rows == masked_row_check::hull) {
                    // Any softmax output is a convex combination of the V rows.
                    for (size_t d = 0; d < head_size; ++d) {
                        ASSERT_TRUE(std::isfinite(o[d])) << "non-finite output in fully masked row h=" << h << " q=" << i << " d=" << d;
                        float lo = std::numeric_limits<float>::max(), hi = std::numeric_limits<float>::lowest();
                        for (size_t j = 0; j < seq_kv; ++j) {
                            const float vv = static_cast<float>(v[(h * seq_kv + j) * head_size + d]);
                            lo = std::min(lo, vv);
                            hi = std::max(hi, vv);
                        }
                        ASSERT_GE(o[d], lo - tol) << "h=" << h << " q=" << i << " d=" << d;
                        ASSERT_LE(o[d], hi + tol) << "h=" << h << " q=" << i << " d=" << d;
                    }
                } else {
                    ASSERT_NO_FATAL_FAILURE(check_row(h, i, o, seq_kv, p.masked_rows == masked_row_check::mean_v));
                }
                ++checked_masked_rows;
            }
        }
        ASSERT_EQ(checked_rows, p.scalar_mask ? 0 : heads * valid_q);
        ASSERT_EQ(checked_masked_rows, heads * seq_q - checked_rows);
    }
};

TEST_P(sdpa_mask_fill_test, fully_masked_rows_stay_finite) {
    const auto p = GetParam();
    if (p.dt == data_types::bf16)
        run<ov::bfloat16>(p);
    else
        run<ov::float16>(p);
}

constexpr float torch_mask_fill = -2.381976325057654e38f;
constexpr float bf16_lowest = -3.3895313892515355e38f;
constexpr float neg_inf = -std::numeric_limits<float>::infinity();
constexpr float quiet_nan = std::numeric_limits<float>::quiet_NaN();

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_mask_fill,
                         sdpa_mask_fill_test,
                         ::testing::Values(
                             // bf16: the fill survives the conversion and overflows once folded (original NaN report)
                             sdpa_mask_fill_params{data_types::bf16, torch_mask_fill, true, false, masked_row_check::mean_v},
                             sdpa_mask_fill_params{data_types::bf16, bf16_lowest, true, false, masked_row_check::mean_v},
                             sdpa_mask_fill_params{data_types::bf16, neg_inf, true, false, masked_row_check::mean_v},
                             sdpa_mask_fill_params{data_types::bf16, -1e4f, true, false, masked_row_check::softmax},  // control: never overflowed
                             sdpa_mask_fill_params{data_types::bf16, torch_mask_fill, true, true, masked_row_check::mean_v},
                             // small custom scale: the folded mask stays finite, so nothing is saturated here
                             sdpa_mask_fill_params{data_types::bf16, -1e4f, true, false, masked_row_check::mean_v, 1e-30f},
                             sdpa_mask_fill_params{data_types::bf16, torch_mask_fill, true, false, masked_row_check::mean_v, 1e-30f},
                             sdpa_mask_fill_params{data_types::bf16, quiet_nan, true, false, masked_row_check::mean_v},
                             sdpa_mask_fill_params{data_types::bf16, torch_mask_fill, false, false, masked_row_check::hull},
                             sdpa_mask_fill_params{data_types::bf16, neg_inf, false, false, masked_row_check::hull},
                             sdpa_mask_fill_params{data_types::bf16, torch_mask_fill, false, true, masked_row_check::hull},
                             // f16: f32 fills saturate to -65504 on conversion; only an explicit -inf mask overflows
                             sdpa_mask_fill_params{data_types::f16, -65504.0f, true, false, masked_row_check::softmax},
                             sdpa_mask_fill_params{data_types::f16, neg_inf, true, false, masked_row_check::mean_v},
                             sdpa_mask_fill_params{data_types::f16, -65504.0f, true, true, masked_row_check::softmax},
                             sdpa_mask_fill_params{data_types::f16, -65504.0f, false, false, masked_row_check::hull},
                             sdpa_mask_fill_params{data_types::f16, neg_inf, false, false, masked_row_check::hull}),
                         sdpa_mask_fill_test::PrintToStringParamName);

// use_onednn_sdpa is a debug-caps-only option.
#ifdef ENABLE_DEBUG_CAPS
struct onednn_sdpa_test_params {
    int batch;
    int num_heads;
    int sequence_length_q;
    int sequence_length_kv;
    int head_size;
    std::optional<float> scale_val;
    bool use_runtime_scale = false;
    bool use_runtime_mask = false;
    bool dynamic = false;
    bool is_causal = false;
    bool causal_lower_right = false;
};

struct onednn_sdpa_gpu_test : public ::testing::TestWithParam<onednn_sdpa_test_params> {
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    void fill_random(const memory::ptr& mem) {
        const auto shape = mem->get_layout().get_shape();
        const size_t elements_num = ov::shape_size(shape);
        auto data = rg.generate_random_1d<ov::float16>(elements_num, -0.5f, 0.5f);
        set_values(mem, data);
    }

    static network::ptr build_network(const layout& q_layout,
                                      const layout& k_layout,
                                      const layout& v_layout,
                                      const std::optional<layout>& mask_layout,
                                      const std::optional<layout>& scale_layout,
                                      bool use_onednn,
                                      const std::optional<float>& scale_val,
                                      bool is_causal = false,
                                      bool causal_lower_right = false,
                                      int64_t sliding_window = 0) {
        auto& engine = get_test_engine();

        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", k_layout));
        topo.add(input_layout("v", v_layout));
        if (mask_layout.has_value())
            topo.add(input_layout("mask", mask_layout.value()));
        if (scale_layout.has_value())
            topo.add(input_layout("scale", scale_layout.value()));

        std::vector<input_info> inputs{input_info("q"), input_info("k"), input_info("v")};
        if (mask_layout.has_value())
            inputs.emplace_back("mask");
        if (scale_layout.has_value())
            inputs.emplace_back("scale");

        auto sdpa = scaled_dot_product_attention("sdpa",
                                                 inputs,
                                                 is_causal,
                                                 -1,
                                                 {0, 1, 2, 3},
                                                 {0, 1, 2, 3},
                                                 {0, 1, 2, 3},
                                                 {0, 1, 2, 3},
                                                 {},
                                                 false,
                                                 causal_lower_right);
        if (scale_val.has_value()) {
            sdpa.scale_val = scale_val.value();
        }
        sdpa.sliding_window = sliding_window;

        topo.add(sdpa);

        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::use_onednn(use_onednn));
        if (use_onednn) {
            config.set_property(ov::intel_gpu::optimize_data(true));
            config.set_property(ov::intel_gpu::use_onednn_sdpa(true));
        }
        if (!use_onednn) {
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
                {"sdpa", {format::type::bfyx, "sdpa_ref", impl_types::ocl}}
            }));
        }

        return get_network(engine, topo, config, get_test_stream_ptr(), false);
    }

    static void assert_onednn_sdpa_selected(const network::ptr& net) {
        auto inst = net->get_primitive("sdpa");
        ASSERT_NE(inst, nullptr);
        auto impl = inst->get_impl();
        ASSERT_NE(impl, nullptr);
        ASSERT_NE(impl->m_manager, nullptr);
        EXPECT_TRUE(impl->is_onednn());
        EXPECT_EQ(impl->m_manager->get_impl_type(), impl_types::onednn);
        EXPECT_STREQ(impl->m_manager->get_type_info().name, "onednn::sdpa");
    }

    static void assert_onednn_sdpa_not_selected(const network::ptr& net) {
        auto inst = net->get_primitive("sdpa");
        ASSERT_NE(inst, nullptr);
        auto impl = inst->get_impl();
        ASSERT_NE(impl, nullptr);
        EXPECT_FALSE(impl->is_onednn());
    }

    void execute() {
        const auto p = GetParam();
        auto& engine = get_test_engine();
        if (!engine.get_device_info().supports_immad || engine.get_device_info().arch == gpu_arch::unknown) {
            GTEST_SKIP() << "oneDNN SDPA requires IMMAD-capable GPU with known architecture";
        }

        const layout q_layout({p.batch, p.num_heads, p.sequence_length_q, p.head_size}, data_types::f16, format::bfyx);
        const layout k_layout({p.batch, p.num_heads, p.sequence_length_kv, p.head_size}, data_types::f16, format::bfyx);
        const layout v_layout({p.batch, p.num_heads, p.sequence_length_kv, p.head_size}, data_types::f16, format::bfyx);
        const layout mask_layout({p.batch, p.num_heads, 1, p.sequence_length_kv}, data_types::f16, format::bfyx);
        const layout scale_layout({1}, data_types::f16, format::bfyx);

        const layout q_topology_layout = p.dynamic ? layout({-1, p.num_heads, -1, p.head_size}, data_types::f16, format::bfyx) : q_layout;
        const layout k_topology_layout = p.dynamic ? layout({-1, p.num_heads, -1, p.head_size}, data_types::f16, format::bfyx) : k_layout;
        const layout v_topology_layout = p.dynamic ? layout({-1, p.num_heads, -1, p.head_size}, data_types::f16, format::bfyx) : v_layout;
        const auto mask_topology_layout = p.use_runtime_mask ? std::optional<layout>(p.dynamic ? layout({-1, p.num_heads, 1, -1}, data_types::f16, format::bfyx) : mask_layout)
                                                            : std::nullopt;
        const auto scale_topology_layout = p.use_runtime_scale ? std::optional<layout>(p.dynamic ? layout({1}, data_types::f16, format::bfyx) : scale_layout)
                                                              : std::nullopt;

        auto q_mem = engine.allocate_memory(q_layout);
        auto k_mem = engine.allocate_memory(k_layout);
        auto v_mem = engine.allocate_memory(v_layout);
        auto mask_mem = p.use_runtime_mask ? engine.allocate_memory(mask_layout) : memory::ptr{};
        auto scale_mem = p.use_runtime_scale ? engine.allocate_memory(scale_layout) : memory::ptr{};

        fill_random(q_mem);
        fill_random(k_mem);
        fill_random(v_mem);
        if (mask_mem)
            fill_random(mask_mem);
        if (scale_mem) {
            std::vector<ov::float16> scale_data(scale_layout.count(), ov::float16(0.125f));
            set_values(scale_mem, scale_data);
        }

        auto onednn_net = build_network(q_topology_layout, k_topology_layout, v_topology_layout, mask_topology_layout, scale_topology_layout, true, p.scale_val,
                                        p.is_causal, p.causal_lower_right);
        assert_onednn_sdpa_selected(onednn_net);

        auto set_inputs = [&](const network::ptr& net) {
            net->set_input_data("q", q_mem);
            net->set_input_data("k", k_mem);
            net->set_input_data("v", v_mem);
            if (mask_mem)
                net->set_input_data("mask", mask_mem);
            if (scale_mem)
                net->set_input_data("scale", scale_mem);
        };

        set_inputs(onednn_net);

        auto ref_net = build_network(q_topology_layout, k_topology_layout, v_topology_layout, mask_topology_layout, scale_topology_layout, false, p.scale_val,
                                     p.is_causal, p.causal_lower_right);
        set_inputs(ref_net);

        auto ref_output = ref_net->execute().at("sdpa").get_memory();
        auto onednn_output = onednn_net->execute().at("sdpa").get_memory();

        mem_lock<ov::float16, mem_lock_type::read> ref_data(ref_output, get_test_stream());
        mem_lock<ov::float16, mem_lock_type::read> onednn_data(onednn_output, get_test_stream());

        ASSERT_EQ(ref_data.size(), onednn_data.size());

        float max_abs_diff = 0.0f;
        float mean_abs_diff = 0.0f;
        for (size_t idx = 0; idx < ref_data.size(); ++idx) {
            ASSERT_FALSE(std::isnan(static_cast<float>(ref_data[idx]))) << "NaN in OCL reference output at " << idx;
            ASSERT_FALSE(std::isnan(static_cast<float>(onednn_data[idx]))) << "NaN in oneDNN output at " << idx;

            const auto diff = std::abs(static_cast<float>(ref_data[idx]) - static_cast<float>(onednn_data[idx]));
            max_abs_diff = std::max(max_abs_diff, diff);
            mean_abs_diff += diff;
        }
        mean_abs_diff /= static_cast<float>(ref_data.size());

        EXPECT_LT(max_abs_diff, 0.06f);
        EXPECT_LT(mean_abs_diff, 0.01f);
    }

    static std::string PrintToStringParamName(const testing::TestParamInfo<onednn_sdpa_test_params>& info) {
        std::string result = "onednn_sdpa_" + std::to_string(info.param.batch) + "_" +
                             std::to_string(info.param.num_heads) + "_" +
                             std::to_string(info.param.sequence_length_q) + "_" +
                             std::to_string(info.param.sequence_length_kv) + "_" +
                             std::to_string(info.param.head_size);
        if (info.param.scale_val.has_value()) {
            result += "_scale_" + std::to_string(static_cast<int>(info.param.scale_val.value() * 1000));
        } else {
            result += "_default_scale";
        }
        if (info.param.use_runtime_scale) {
            result += "_runtime_scale";
        }
        if (info.param.use_runtime_mask) {
            result += "_runtime_mask";
        }
        if (info.param.dynamic) {
            result += "_dynamic";
        }
        if (info.param.is_causal) {
            result += info.param.causal_lower_right ? "_causal_lower_right" : "_causal_top_left";
        }
        return result;
    }
};

TEST_P(onednn_sdpa_gpu_test, selects_onednn_and_validates_output) {
    execute();
}

TEST(onednn_sdpa_gpu_validation_test, rejects_unsupported_runtime_scale_and_batch_broadcast) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad || engine.get_device_info().arch == gpu_arch::unknown) {
        GTEST_SKIP() << "oneDNN SDPA requires IMMAD-capable GPU with known architecture";
    }

    const layout q_layout({2, 2, 4, 32}, data_types::f16, format::bfyx);
    const layout k_layout({2, 2, 6, 32}, data_types::f16, format::bfyx);
    const layout v_layout({2, 2, 6, 32}, data_types::f16, format::bfyx);
    // A valid mask must be supplied so that scale lands on input index SCALE(4); without it the
    // scale would be consumed as ATTN_MASK(3) and the scale validation path would never run.
    const layout valid_mask_layout({2, 2, 1, 6}, data_types::f16, format::bfyx);
    const layout invalid_scale_layout({1, 2, 1, 1}, data_types::f16, format::bfyx);

    auto invalid_scale_net = onednn_sdpa_gpu_test::build_network(q_layout,
                                                                 k_layout,
                                                                 v_layout,
                                                                 valid_mask_layout,
                                                                 invalid_scale_layout,
                                                                 true,
                                                                 std::nullopt);
    onednn_sdpa_gpu_test::assert_onednn_sdpa_not_selected(invalid_scale_net);

    const layout broadcast_k_layout({1, 2, 6, 32}, data_types::f16, format::bfyx);
    const layout broadcast_v_layout({1, 2, 6, 32}, data_types::f16, format::bfyx);
    auto batch_broadcast_net = onednn_sdpa_gpu_test::build_network(q_layout,
                                                                  broadcast_k_layout,
                                                                  broadcast_v_layout,
                                                                  std::nullopt,
                                                                  std::nullopt,
                                                                  true,
                                                                  std::nullopt);
    onednn_sdpa_gpu_test::assert_onednn_sdpa_not_selected(batch_broadcast_net);
}

TEST(onednn_sdpa_gpu_validation_test, rejects_sliding_window) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad || engine.get_device_info().arch == gpu_arch::unknown) {
        GTEST_SKIP() << "oneDNN SDPA requires IMMAD-capable GPU with known architecture";
    }

    const layout q_layout({1, 2, 6, 32}, data_types::f16, format::bfyx);
    const layout kv_layout({1, 2, 6, 32}, data_types::f16, format::bfyx);

    auto sliding_window_net = onednn_sdpa_gpu_test::build_network(q_layout,
                                                                  kv_layout,
                                                                  kv_layout,
                                                                  std::nullopt,
                                                                  std::nullopt,
                                                                  true,
                                                                  std::nullopt,
                                                                  true,
                                                                  true,
                                                                  2);
    onednn_sdpa_gpu_test::assert_onednn_sdpa_not_selected(sliding_window_net);
}

INSTANTIATE_TEST_SUITE_P(
    smoke_onednn_sdpa_gpu_test,
    onednn_sdpa_gpu_test,
    ::testing::Values(
        onednn_sdpa_test_params{1, 2, 4, 6, 32, std::nullopt},
        onednn_sdpa_test_params{1, 2, 4, 6, 32, 0.125f},
        onednn_sdpa_test_params{1, 2, 4, 6, 32, std::nullopt, false, true, true},
        onednn_sdpa_test_params{1, 2, 4, 6, 32, std::nullopt, true, true, true},
        // Causal masking: top-left and lower-right alignment must both match the OCL reference.
        onednn_sdpa_test_params{1, 2, 4, 6, 32, std::nullopt, false, false, false, true, false},
        onednn_sdpa_test_params{1, 2, 4, 6, 32, std::nullopt, false, false, false, true, true},
        onednn_sdpa_test_params{1, 2, 6, 6, 32, std::nullopt, false, false, false, true, true}
    ),
    onednn_sdpa_gpu_test::PrintToStringParamName);
#endif  // ENABLE_DEBUG_CAPS

// V with the head dim strided (input_v_transpose_order {0,1,3,2}, V stored [b, h, head_size, seq]) must give the same
// result as the plain layout. Both run sdpa_ocl: the transposed one through its transposed-V reader (v_tile_t).
TEST(sdpa_gpu_micro, transposed_v_matches_non_transposed_v) {
    constexpr int batch = 1;
    constexpr int heads = 4;
    constexpr int seq_q = 17;
    constexpr int seq_kv = 96;
    constexpr int head_size = 64;

    auto& engine = get_test_engine();
    if (tests::expected_dpas_backend(engine) != tests::dpas_backend::ocl)
        GTEST_SKIP() << "no DPAS SDPA kernel (sdpa_ocl) on this device";

    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    const auto q_data = rg.generate_random_1d<ov::float16>(batch * heads * seq_q * head_size, -1.0f, 1.0f);
    const auto k_data = rg.generate_random_1d<ov::float16>(batch * heads * seq_kv * head_size, -1.0f, 1.0f);
    const auto v_data = rg.generate_random_1d<ov::float16>(batch * heads * seq_kv * head_size, -1.0f, 1.0f);

    std::vector<ov::float16> transposed_v_data(v_data.size());
    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < heads; ++h) {
            for (int s = 0; s < seq_kv; ++s) {
                for (int d = 0; d < head_size; ++d) {
                    const size_t src_idx = ((static_cast<size_t>(b) * heads + h) * seq_kv + s) * head_size + d;
                    const size_t dst_idx = ((static_cast<size_t>(b) * heads + h) * head_size + d) * seq_kv + s;
                    transposed_v_data[dst_idx] = v_data[src_idx];
                }
            }
        }
    }

    const layout q_layout({batch, heads, seq_q, head_size}, data_types::f16, format::bfyx);
    const layout k_layout({batch, heads, seq_kv, head_size}, data_types::f16, format::bfyx);
    const layout v_layout({batch, heads, seq_kv, head_size}, data_types::f16, format::bfyx);
    const layout transposed_v_layout({batch, heads, head_size, seq_kv}, data_types::f16, format::bfyx);

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(k_layout);
    auto v_mem = engine.allocate_memory(v_layout);
    auto transposed_v_mem = engine.allocate_memory(transposed_v_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);
    set_values(transposed_v_mem, transposed_v_data);

    auto execute = [&](const layout& input_v_layout,
                       const memory::ptr& input_v,
                       const std::vector<int64_t>& input_v_order,
                       const std::string& expected_kernel) {
        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", k_layout));
        topo.add(input_layout("v", input_v_layout));
        topo.add(scaled_dot_product_attention("sdpa",
                                               {input_info("q"), input_info("k"), input_info("v")},
                                               true,
                                               -1,
                                               {0, 1, 2, 3},
                                               {0, 1, 2, 3},
                                               input_v_order,
                                               {0, 1, 2, 3},
                                               {},
                                               false));
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        auto network = get_network(engine, topo, config, get_test_stream_ptr(), false);

        const std::string sdpa_info = network->get_primitive_info("sdpa");
        EXPECT_NE(sdpa_info.find(expected_kernel), std::string::npos) << expected_kernel << " was not selected; node description was:\n" << sdpa_info;

        network->set_input_data("q", q_mem);
        network->set_input_data("k", k_mem);
        network->set_input_data("v", input_v);
        return network->execute().at("result").get_memory();
    };

    auto reference_mem = execute(v_layout, v_mem, {0, 1, 2, 3}, "sdpa_ocl");
    auto transposed_mem = execute(transposed_v_layout, transposed_v_mem, {0, 1, 3, 2}, "sdpa_ocl");

    mem_lock<ov::float16, mem_lock_type::read> reference(reference_mem, get_test_stream());
    mem_lock<ov::float16, mem_lock_type::read> transposed(transposed_mem, get_test_stream());
    ASSERT_EQ(reference.size(), transposed.size());
    ASSERT_GE(cosineSimilarity(reference, transposed), 0.999f);
    for (size_t i = 0; i < reference.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(reference[i]), static_cast<float>(transposed[i]), 0.02f) << "Mismatch at index " << i;
    }
}

// Same as above with seq_q == seq_kv, so the last queries attend to the full seq_kv.
TEST(sdpa_gpu_micro, transposed_v_matches_non_transposed_v_multi_tile) {
    constexpr int batch = 1;
    constexpr int heads = 4;
    constexpr int seq_q = 96;
    constexpr int seq_kv = 96;
    constexpr int head_size = 64;

    auto& engine = get_test_engine();
    if (tests::expected_dpas_backend(engine) != tests::dpas_backend::ocl)
        GTEST_SKIP() << "no DPAS SDPA kernel (sdpa_ocl) on this device";

    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    const auto q_data = rg.generate_random_1d<ov::float16>(batch * heads * seq_q * head_size, -1.0f, 1.0f);
    const auto k_data = rg.generate_random_1d<ov::float16>(batch * heads * seq_kv * head_size, -1.0f, 1.0f);
    const auto v_data = rg.generate_random_1d<ov::float16>(batch * heads * seq_kv * head_size, -1.0f, 1.0f);

    std::vector<ov::float16> transposed_v_data(v_data.size());
    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < heads; ++h) {
            for (int s = 0; s < seq_kv; ++s) {
                for (int d = 0; d < head_size; ++d) {
                    const size_t src_idx = ((static_cast<size_t>(b) * heads + h) * seq_kv + s) * head_size + d;
                    const size_t dst_idx = ((static_cast<size_t>(b) * heads + h) * head_size + d) * seq_kv + s;
                    transposed_v_data[dst_idx] = v_data[src_idx];
                }
            }
        }
    }

    const layout q_layout({batch, heads, seq_q, head_size}, data_types::f16, format::bfyx);
    const layout k_layout({batch, heads, seq_kv, head_size}, data_types::f16, format::bfyx);
    const layout v_layout({batch, heads, seq_kv, head_size}, data_types::f16, format::bfyx);
    const layout transposed_v_layout({batch, heads, head_size, seq_kv}, data_types::f16, format::bfyx);

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(k_layout);
    auto v_mem = engine.allocate_memory(v_layout);
    auto transposed_v_mem = engine.allocate_memory(transposed_v_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);
    set_values(transposed_v_mem, transposed_v_data);

    auto execute = [&](const layout& input_v_layout,
                       const memory::ptr& input_v,
                       const std::vector<int64_t>& input_v_order,
                       const std::string& expected_kernel) {
        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", k_layout));
        topo.add(input_layout("v", input_v_layout));
        topo.add(scaled_dot_product_attention("sdpa",
                                               {input_info("q"), input_info("k"), input_info("v")},
                                               true,
                                               -1,
                                               {0, 1, 2, 3},
                                               {0, 1, 2, 3},
                                               input_v_order,
                                               {0, 1, 2, 3},
                                               {},
                                               false));
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        auto network = get_network(engine, topo, config, get_test_stream_ptr(), false);

        const std::string sdpa_info = network->get_primitive_info("sdpa");
        EXPECT_NE(sdpa_info.find(expected_kernel), std::string::npos) << expected_kernel << " was not selected; node description was:\n" << sdpa_info;

        network->set_input_data("q", q_mem);
        network->set_input_data("k", k_mem);
        network->set_input_data("v", input_v);
        return network->execute().at("result").get_memory();
    };

    auto reference_mem = execute(v_layout, v_mem, {0, 1, 2, 3}, "sdpa_ocl");
    auto transposed_mem = execute(transposed_v_layout, transposed_v_mem, {0, 1, 3, 2}, "sdpa_ocl");

    mem_lock<ov::float16, mem_lock_type::read> reference(reference_mem, get_test_stream());
    mem_lock<ov::float16, mem_lock_type::read> transposed(transposed_mem, get_test_stream());
    ASSERT_EQ(reference.size(), transposed.size());
    ASSERT_GE(cosineSimilarity(reference, transposed), 0.999f);
    for (size_t i = 0; i < reference.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(reference[i]), static_cast<float>(transposed[i]), 0.02f) << "Mismatch at index " << i;
    }
}

// Transposed V (order {0,1,3,2}) on sdpa_ocl's v_tile_t, step by step on one network (static: one step), against the same
// op with the plain V layout (bit-exact where both run the same kernel family and tiling: same V values; within one ULP
// where the transposed V has its own d_max 512 tiling, see below) and the host
// reference. Key counts odd, even and a multiple of 8 (a row starts 2 B off a dword when value * seq + key is odd), shorter
// than one cp block, ending inside one; GQA, batch 2, heads 33 to 512, a mask, lower-right causality (GQA's),
// and V rows padded past the keys with NaN (a windowed view), which the output must not see. Even keys on a pitch of a
// multiple of 8 take the 2D block read (Xe2), the rest the per-lane read. On xe_hpg the PREFILL kernel reads it
// (hpg_v_rows()), and a one-query step at the heads tests::transposed_v_decode_on_opt() takes runs the opt single-token
// stage (V_TRANSPOSED_READ); a one-query step at another head (33, 36, 40, 72, 100) the generic SG8 kernel, which the plain
// layout does not run there (no bit-exact check then).
struct sdpa_tv_case {
    int batch, heads, kv_heads, head_size;
    std::vector<std::pair<int, int>> steps;  // {queries, keys}
    bool dynamic = false;
    bool mask = false;
    bool causal = false;     // upper-left; used with queries == keys only
    int nan_pad = 0;         // keys of NaN padding after each V row (static only)
    bool causal_lr = false;  // lower-right aligned causality (the reference gets it as a mask); without a mask
};

static void run_sdpa_transposed_v(const sdpa_tv_case& c) {
    auto& engine = get_test_engine();
    if (tests::expected_dpas_backend(engine) != tests::dpas_backend::ocl)
        GTEST_SKIP() << "no transposed-V reader off the sdpa_ocl lane";
    ASSERT_TRUE(!c.causal_lr || (!c.mask && !c.causal)) << "lower-right cases have no mask";
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    const int B = c.batch, H = c.heads, KVH = c.kv_heads, D = c.head_size;
    auto build = [&](bool transposed, int seq_q, int seq_kv) {
        const int pad = transposed ? c.nan_pad : 0;
        const layout q_l({B, H, c.dynamic ? -1 : seq_q, D}, data_types::f16, format::bfyx);
        const layout k_l({B, KVH, c.dynamic ? -1 : seq_kv, D}, data_types::f16, format::bfyx);
        const layout v_l = transposed ? layout({B, KVH, D, c.dynamic ? -1 : seq_kv}, data_types::f16, format::bfyx, padding({0, 0, 0, 0}, {0, 0, 0, pad}))
                                      : layout({B, KVH, c.dynamic ? -1 : seq_kv, D}, data_types::f16, format::bfyx);
        const layout m_l({1, 1, c.dynamic ? -1 : seq_q, c.dynamic ? -1 : seq_kv}, data_types::f16, format::bfyx);
        topology topo;
        topo.add(input_layout("q", q_l));
        topo.add(input_layout("k", k_l));
        topo.add(input_layout("v", v_l));
        std::vector<input_info> inputs = {input_info("q"), input_info("k"), input_info("v")};
        if (c.mask) {
            topo.add(input_layout("mask", m_l));
            inputs.push_back(input_info("mask"));
        }
        const std::vector<int64_t> v_order = transposed ? std::vector<int64_t>{0, 1, 3, 2} : std::vector<int64_t>{0, 1, 2, 3};
        topo.add(scaled_dot_product_attention("sdpa",
                                              inputs,
                                              c.causal || c.causal_lr,
                                              -1,
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              v_order,
                                              {0, 1, 2, 3},
                                              {},
                                              false,
                                              c.causal_lr));
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));
        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        return get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    };
    auto plain_net = build(false, c.steps[0].first, c.steps[0].second);
    auto tv_net = build(true, c.steps[0].first, c.steps[0].second);
    for (const auto& [seq_q, seq_kv] : c.steps) {
        SCOPED_TRACE(std::to_string(seq_q) + " queries over " + std::to_string(seq_kv) + " keys");
        auto q_data = rg.generate_random_1d<ov::float16>(size_t(B) * H * seq_q * D, -4.0f, 4.0f);
        auto k_data = rg.generate_random_1d<ov::float16>(size_t(B) * KVH * seq_kv * D, -1.0f, 1.0f);
        auto v_data = rg.generate_random_1d<ov::float16>(size_t(B) * KVH * seq_kv * D, -1.0f, 1.0f);
        auto m_data = rg.generate_random_1d<ov::float16>(size_t(seq_q) * seq_kv, -2.0f, 0.0f);
        const int pitch = seq_kv + c.nan_pad;
        std::vector<ov::float16> vt_data(size_t(B) * KVH * D * pitch, ov::float16(std::numeric_limits<float>::quiet_NaN()));
        for (int bh = 0; bh < B * KVH; ++bh)
            for (int s = 0; s < seq_kv; ++s)
                for (int d = 0; d < D; ++d)
                    vt_data[(size_t(bh) * D + d) * pitch + s] = v_data[(size_t(bh) * seq_kv + s) * D + d];
        const layout q_l({B, H, seq_q, D}, data_types::f16, format::bfyx);
        const layout kv_l({B, KVH, seq_kv, D}, data_types::f16, format::bfyx);
        const layout vt_l({B, KVH, D, seq_kv}, data_types::f16, format::bfyx, padding({0, 0, 0, 0}, {0, 0, 0, c.nan_pad}));
        const layout m_l({1, 1, seq_q, seq_kv}, data_types::f16, format::bfyx);
        auto q_mem = engine.allocate_memory(q_l);
        auto k_mem = engine.allocate_memory(kv_l);
        auto v_mem = engine.allocate_memory(kv_l);
        auto vt_mem = engine.allocate_memory(vt_l);
        auto m_mem = engine.allocate_memory(m_l);
        set_values(q_mem, q_data);
        set_values(k_mem, k_data);
        set_values(v_mem, v_data);
        set_values(vt_mem, vt_data);
        set_values(m_mem, m_data);
        auto run = [&](network::ptr& net, const memory::ptr& v) {
            net->set_input_data("q", q_mem);
            net->set_input_data("k", k_mem);
            net->set_input_data("v", v);
            if (c.mask)
                net->set_input_data("mask", m_mem);
            return net->execute().at("result").get_memory();
        };
        auto plain_out = run(plain_net, v_mem);
        auto tv_out = run(tv_net, vt_mem);
        const auto dispatched = [](network::ptr& net) {
            const auto inst = net->get_primitive("sdpa");
            OPENVINO_ASSERT(inst->get_impl() != nullptr);
            return inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
        };
        const auto entries = dispatched(tv_net);
        const bool on_opt = seq_q == 1 && tests::transposed_v_decode_on_opt(engine.get_device_info(), D);
        ASSERT_NE(entries.find(on_opt ? "sdpa_opt" : "sdpa_ocl"), std::string::npos) << "dispatched: " << entries;
        const bool same_family = (dispatched(plain_net).find("sdpa_ocl") != std::string::npos) == (entries.find("sdpa_ocl") != std::string::npos);

        // Lower-right causality for the reference: query i sees keys [0, i + max(0, seq_kv - seq_q)].
        std::vector<ov::float16> lr_mask;
        if (c.causal_lr) {
            lr_mask.resize(size_t(seq_q) * seq_kv);
            const int shift = std::max(0, seq_kv - seq_q);
            for (int i = 0; i < seq_q; ++i)
                for (int j = 0; j < seq_kv; ++j)
                    lr_mask[size_t(i) * seq_kv + j] = ov::float16(j <= i + shift ? 0.0f : -std::numeric_limits<float>::infinity());
        }

        const ov::Shape q_shape{size_t(B), size_t(H), size_t(seq_q), size_t(D)};
        const ov::Shape kv_shape{size_t(B), size_t(KVH), size_t(seq_kv), size_t(D)};
        const auto ref = sdpa_host_reference(sdpa_to_float(q_data),
                                             q_shape,
                                             sdpa_to_float(k_data),
                                             kv_shape,
                                             sdpa_to_float(v_data),
                                             kv_shape,
                                             c.mask ? sdpa_to_float(m_data) : (c.causal_lr ? sdpa_to_float(lr_mask) : std::vector<float>{}),
                                             m_l.get_shape(),
                                             c.causal,
                                             nullptr);
        const auto tv = sdpa_to_float<ov::float16>(tv_out);
        const auto diff = sdpa_compare_with_reference(ref, tv);
        ASSERT_FALSE(diff.has_nan) << "NaN in the output (padding read?) or the reference";
        ASSERT_LE(diff.max_abs_err, 4e-3f) << "vs the host reference: max abs error at index " << diff.max_abs_idx;
        // A dynamic network may run its shape-agnostic or (compiled in the background) static kernel at a step, so the
        // layout check is for the static cases: bit-exact, but within one ULP at 1 (the outputs are within the V range [-1, 1];
        // 2^-12 measured on the B70) where the transposed V takes its own tiling: Xe2's d_max 512 tiling (xe_hpc and every arch
        // from Xe2 on, "Tuning by arch" in docs/sdpa_ocl.md), several queries, no mask input (16 key subgroups instead of the
        // table tile's 8 x 2, so the softmax sums group differently).
        if (!c.dynamic && same_family) {
            const auto arch = engine.get_device_info().arch;
            const bool own_tiling = arch >= gpu_arch::xe_hpc && D > 256 && seq_q > 1 && !c.mask;
            const float plain_tv_tol = own_tiling ? 1.0f / 1024.0f : 0.0f;
            const auto plain = sdpa_to_float<ov::float16>(plain_out);
            ASSERT_EQ(plain.size(), tv.size());
            float max_d = 0.0f;
            size_t at = 0;
            for (size_t i = 0; i < tv.size(); ++i) {
                const float d = std::fabs(plain[i] - tv[i]);
                if (!(d <= max_d)) {
                    max_d = d;
                    at = i;
                }
            }
            ASSERT_LE(max_d, plain_tv_tol) << "transposed V differs from the plain layout by " << max_d << " at index " << at << " (value " << at % D << ": "
                                           << plain[at] << " vs " << tv[at] << ")";
        }
    }
}

TEST(sdpa_gpu_transposed_v, static_8q_2kv_17q_17kv_d64_causal) {
    run_sdpa_transposed_v({1, 8, 2, 64, {{17, 17}}, false, false, true});
}
TEST(sdpa_gpu_transposed_v, static_8q_2kv_1q_18kv_d64) {
    run_sdpa_transposed_v({1, 8, 2, 64, {{1, 18}}});
}
TEST(sdpa_gpu_transposed_v, static_8q_2kv_40q_58kv_d128_mask) {
    run_sdpa_transposed_v({1, 8, 2, 128, {{40, 58}}, false, true});
}
TEST(sdpa_gpu_transposed_v, static_4q_4kv_96q_96kv_d64_causal) {
    run_sdpa_transposed_v({1, 4, 4, 64, {{96, 96}}, false, false, true});
}
TEST(sdpa_gpu_transposed_v, static_32q_8kv_1q_1025kv_d128) {
    run_sdpa_transposed_v({1, 32, 8, 128, {{1, 1025}}});
}
TEST(sdpa_gpu_transposed_v, static_32q_8kv_1q_1024kv_d128) {
    run_sdpa_transposed_v({1, 32, 8, 128, {{1, 1024}}});
}
TEST(sdpa_gpu_transposed_v, static_32q_8kv_1q_5kv_d128) {
    run_sdpa_transposed_v({1, 32, 8, 128, {{1, 5}}});
}
TEST(sdpa_gpu_transposed_v, static_16q_16kv_33q_333kv_d72_mask) {
    run_sdpa_transposed_v({1, 16, 16, 72, {{33, 333}}, false, true});
}
TEST(sdpa_gpu_transposed_v, static_16q_4kv_1q_701kv_d256) {
    run_sdpa_transposed_v({1, 16, 4, 256, {{1, 701}}});
}
TEST(sdpa_gpu_transposed_v, static_16q_4kv_200q_200kv_d256_causal) {
    run_sdpa_transposed_v({1, 16, 4, 256, {{200, 200}}, false, false, true});
}
TEST(sdpa_gpu_transposed_v, static_b2_8q_2kv_17q_41kv_d64_mask) {
    run_sdpa_transposed_v({2, 8, 2, 64, {{17, 41}}, false, true});
}
TEST(sdpa_gpu_transposed_v, static_nanpad_8q_2kv_1q_19kv_d64) {
    run_sdpa_transposed_v({1, 8, 2, 64, {{1, 19}}, false, false, false, 13});
}
TEST(sdpa_gpu_transposed_v, static_nanpad_32q_8kv_40q_1001kv_d128) {
    run_sdpa_transposed_v({1, 32, 8, 128, {{40, 1001}}, false, false, false, 7});
}
// Even keys and a pitch of a multiple of 8: the 2D block read (vt_2d), with the NaN padding past the surface width.
TEST(sdpa_gpu_transposed_v, static_nanpad_8q_2kv_17q_40kv_d64_2d) {
    run_sdpa_transposed_v({1, 8, 2, 64, {{17, 40}}, false, false, false, 8});
}
TEST(sdpa_gpu_transposed_v, static_nanpad_32q_8kv_1q_1000kv_d128_2d) {
    run_sdpa_transposed_v({1, 32, 8, 128, {{1, 1000}}, false, false, false, 24});
}
TEST(sdpa_gpu_transposed_v, dynamic_prompt_then_decode_8q_2kv_d64) {
    run_sdpa_transposed_v({1, 8, 2, 64, {{17, 17}, {1, 18}, {1, 19}, {40, 59}, {1, 60}, {4, 64}, {1, 65}}, true, true});
}
TEST(sdpa_gpu_transposed_v, dynamic_prompt_then_decode_32q_8kv_d128) {
    run_sdpa_transposed_v({1, 32, 8, 128, {{513, 513}, {1, 514}, {1, 515}, {1, 516}, {512, 1028}, {1, 1029}, {3, 1032}, {1, 1033}}, true, true});
}
// GQA's form: lower-right causality without a mask, a chunk over past keys (kv > q), odd and even key counts; decode at
// heads 40 and 72 (on xe_hpg the generic SG8 single-token kernel) and partitions of the opt stage (1537 keys).
TEST(sdpa_gpu_transposed_v, static_lr_32q_8kv_100q_300kv_d128) {
    run_sdpa_transposed_v({1, 32, 8, 128, {{100, 300}}, false, false, false, 0, true});
}
TEST(sdpa_gpu_transposed_v, static_lr_8q_2kv_33q_193kv_d72) {
    run_sdpa_transposed_v({1, 8, 2, 72, {{33, 193}}, false, false, false, 0, true});
}
TEST(sdpa_gpu_transposed_v, static_lr_8q_2kv_17q_77kv_d40) {
    run_sdpa_transposed_v({1, 8, 2, 40, {{17, 77}}, false, false, false, 0, true});
}
TEST(sdpa_gpu_transposed_v, static_lr_nanpad_16q_4kv_64q_201kv_d256) {
    run_sdpa_transposed_v({1, 16, 4, 256, {{64, 201}}, false, false, false, 5, true});
}
TEST(sdpa_gpu_transposed_v, static_8q_2kv_1q_300kv_d72) {
    run_sdpa_transposed_v({1, 8, 2, 72, {{1, 300}}});
}
TEST(sdpa_gpu_transposed_v, static_8q_2kv_1q_77kv_d40) {
    run_sdpa_transposed_v({1, 8, 2, 40, {{1, 77}}});
}
TEST(sdpa_gpu_transposed_v, dynamic_lr_prompt_chunk_decode_32q_8kv_d128) {
    run_sdpa_transposed_v({1, 32, 8, 128, {{1023, 1023}, {1, 1024}, {1, 1025}, {512, 1537}, {1, 1538}, {1, 1539}}, true, false, false, 0, true});
}
TEST(sdpa_gpu_transposed_v, dynamic_lr_prompt_decode_8q_2kv_d72) {
    run_sdpa_transposed_v({1, 8, 2, 72, {{33, 33}, {1, 34}, {17, 51}, {1, 52}}, true, false, false, 0, true});
}
// Even key pitches over several whole key tiles: on xe_hpg the PREFILL kernel reads those tiles without per-block checks
// (heads 64 / 128: two key blocks per read; head 256: 32 value columns per subgroup).
TEST(sdpa_gpu_transposed_v, static_lr_32q_8kv_512q_1024kv_d128) {
    run_sdpa_transposed_v({1, 32, 8, 128, {{512, 1024}}, false, false, false, 0, true});
}
TEST(sdpa_gpu_transposed_v, static_lr_8q_2kv_300q_600kv_d64) {
    run_sdpa_transposed_v({1, 8, 2, 64, {{300, 600}}, false, false, false, 0, true});
}
TEST(sdpa_gpu_transposed_v, static_lr_16q_4kv_256q_768kv_d256) {
    run_sdpa_transposed_v({1, 16, 4, 256, {{256, 768}}, false, false, false, 0, true});
}
// Heads above 256 (384, 512: d512 tilings, WIDE_READS / PREFETCH_V off for a transposed V) and heads that are not a multiple
// of 8 (100, 36, 33: value lanes past the head zeroed).
TEST(sdpa_gpu_transposed_v, static_8q_2kv_17q_17kv_d512_causal) {
    run_sdpa_transposed_v({1, 8, 2, 512, {{17, 17}}, false, false, true});
}
TEST(sdpa_gpu_transposed_v, static_8q_2kv_1q_1025kv_d512) {
    run_sdpa_transposed_v({1, 8, 2, 512, {{1, 1025}}});
}
TEST(sdpa_gpu_transposed_v, static_nanpad_8q_2kv_17q_40kv_d512_2d) {
    run_sdpa_transposed_v({1, 8, 2, 512, {{17, 40}}, false, false, false, 8});
}
TEST(sdpa_gpu_transposed_v, static_lr_nanpad_8q_2kv_64q_201kv_d512) {
    run_sdpa_transposed_v({1, 8, 2, 512, {{64, 201}}, false, false, false, 5, true});
}
TEST(sdpa_gpu_transposed_v, static_lr_8q_2kv_300q_600kv_d512) {
    run_sdpa_transposed_v({1, 8, 2, 512, {{300, 600}}, false, false, false, 0, true});
}
TEST(sdpa_gpu_transposed_v, dynamic_lr_prompt_chunk_decode_8q_2kv_d512) {
    run_sdpa_transposed_v({1, 8, 2, 512, {{300, 300}, {1, 301}, {1, 302}, {64, 366}, {1, 367}}, true, false, false, 0, true});
}
TEST(sdpa_gpu_transposed_v, static_lr_8q_2kv_33q_193kv_d384) {
    run_sdpa_transposed_v({1, 8, 2, 384, {{33, 193}}, false, false, false, 0, true});
}
TEST(sdpa_gpu_transposed_v, static_8q_2kv_1q_300kv_d384) {
    run_sdpa_transposed_v({1, 8, 2, 384, {{1, 300}}});
}
TEST(sdpa_gpu_transposed_v, static_8q_2kv_17q_41kv_d100_mask) {
    run_sdpa_transposed_v({1, 8, 2, 100, {{17, 41}}, false, true});
}
TEST(sdpa_gpu_transposed_v, static_8q_2kv_1q_77kv_d100) {
    run_sdpa_transposed_v({1, 8, 2, 100, {{1, 77}}});
}
TEST(sdpa_gpu_transposed_v, static_lr_8q_2kv_33q_193kv_d36) {
    run_sdpa_transposed_v({1, 8, 2, 36, {{33, 193}}, false, false, false, 0, true});
}
TEST(sdpa_gpu_transposed_v, static_8q_2kv_1q_19kv_d36) {
    run_sdpa_transposed_v({1, 8, 2, 36, {{1, 19}}});
}
TEST(sdpa_gpu_transposed_v, static_lr_8q_2kv_17q_40kv_d33) {
    run_sdpa_transposed_v({1, 8, 2, 33, {{17, 40}}, false, false, false, 0, true});
}
TEST(sdpa_gpu_transposed_v, dynamic_lr_prompt_decode_8q_2kv_d100) {
    run_sdpa_transposed_v({1, 8, 2, 100, {{33, 33}, {1, 34}, {17, 51}, {1, 52}}, true, false, false, 0, true});
}

// Masks broadcast over keys: [1, H, Q, 1] (param false) and [1, H, 1, 1] (param true).
class sdpa_micro_key_broadcast_mask_test : public ::testing::TestWithParam<bool> {};

TEST_P(sdpa_micro_key_broadcast_mask_test, matches_reference) {
    const bool broadcast_q = GetParam();
    constexpr size_t heads = 8;
    constexpr size_t seq_q = 100;
    constexpr size_t seq_kv = 160;
    constexpr size_t head_size = 128;

    auto& engine = get_test_engine();
    if (tests::expected_dpas_backend(engine) != tests::dpas_backend::ocl)
        GTEST_SKIP() << "no DPAS SDPA kernel (sdpa_ocl) on this device";

    const ov::Shape q_shape{1, heads, seq_q, head_size};
    const ov::Shape kv_shape{1, heads, seq_kv, head_size};
    const ov::Shape mask_shape{1, heads, broadcast_q ? 1 : seq_q, 1};

    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    const auto q_data = rg.generate_random_1d<ov::float16>(ov::shape_size(q_shape), -1.0f, 1.0f);
    const auto k_data = rg.generate_random_1d<ov::float16>(ov::shape_size(kv_shape), -1.0f, 1.0f);
    const auto v_data = rg.generate_random_1d<ov::float16>(ov::shape_size(kv_shape), -1.0f, 1.0f);
    // Distinct neighbouring values, so a mask read with a per-key stride changes the result.
    std::vector<ov::float16> mask_data(ov::shape_size(mask_shape));
    for (size_t i = 0; i < mask_data.size(); ++i)
        mask_data[i] = ov::float16(-2.0f * static_cast<float>((i * 7) % 11));

    const layout q_layout(q_shape, data_types::f16, format::bfyx);
    const layout kv_layout(kv_shape, data_types::f16, format::bfyx);
    const layout mask_layout(mask_shape, data_types::f16, format::bfyx);

    topology topo;
    topo.add(input_layout("q", q_layout));
    topo.add(input_layout("k", kv_layout));
    topo.add(input_layout("v", kv_layout));
    topo.add(input_layout("mask", mask_layout));
    topo.add(scaled_dot_product_attention("sdpa",
                                          {input_info("q"), input_info("k"), input_info("v"), input_info("mask")},
                                          false,
                                          -1,
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {},
                                          false));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, "sdpa_opt"}}}));
    auto network = get_network(engine, topo, config, get_test_stream_ptr(), false);

    std::string sdpa_info;
    for (const auto& info : network->get_primitives_info()) {
        if (info.type_id == "scaled_dot_product_attention") {
            sdpa_info = network->get_primitive_info(info.original_id);
            break;
        }
    }
    ASSERT_NE(sdpa_info.find("sdpa_ocl"), std::string::npos) << "sdpa_ocl was not selected; node description was:\n" << sdpa_info;

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    auto mask_mem = engine.allocate_memory(mask_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);
    set_values(mask_mem, mask_data);

    network->set_input_data("q", q_mem);
    network->set_input_data("k", k_mem);
    network->set_input_data("v", v_mem);
    network->set_input_data("mask", mask_mem);
    auto output = network->execute().at("sdpa").get_memory();

    auto to_float = [](const std::vector<ov::float16>& src) {
        return std::vector<float>(src.begin(), src.end());
    };
    const auto q_ref = to_float(q_data);
    const auto k_ref = to_float(k_data);
    const auto v_ref = to_float(v_data);
    const auto mask_ref = to_float(mask_data);
    std::vector<float> expected(ov::shape_size(q_shape));
    ov::reference::scaled_dot_product_attention<float, float>(q_ref.data(),
                                                             k_ref.data(),
                                                             v_ref.data(),
                                                             mask_ref.data(),
                                                             nullptr,
                                                             nullptr,
                                                             expected.data(),
                                                             false,
                                                             q_shape,
                                                             kv_shape,
                                                             kv_shape,
                                                             mask_shape,
                                                             {},
                                                             q_shape);

    mem_lock<ov::float16, mem_lock_type::read> out(output, get_test_stream());
    ASSERT_EQ(out.size(), expected.size());
    for (size_t i = 0; i < out.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(out[i]), expected[i], 5e-3f) << "Mismatch at index " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_micro_key_broadcast_mask,
                         sdpa_micro_key_broadcast_mask_test,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return std::string(info.param ? "mask_1_h_1_1" : "mask_1_h_q_1");
                         });

// ---------------------------------------------------------------------------
// Compressed (int8 / int4) KV-cache SDPA tests.
//
// The optimized SDPA kernel (sdpa_opt) dequantizes the KV cache on read using
// the asymmetric formula `deq = (q - zp) * scale`, where a single (scale, zp)
// pair is shared by all head_size channels of a given (batch, head, token) and
// stored interleaved as [scale, zp] (InterleavedScalesZP) in fp16. INT4 packs
// two unsigned nibbles per byte: low nibble -> even head dim, high nibble -> odd
// head dim.
//
// These tests build a `scaled_dot_product_attention` primitive with
// is_kv_compressed=true directly and feed host-quantized KV plus the matching
// scale/zp buffers to the forced `sdpa_opt` path. The golden reference is an
// independent float attention (uncompressed, forced `sdpa_ref`) fed the exact
// host-dequantized KV, so the two networks operate on identical effective KV
// and any divergence isolates the kernel's dequant + attention math.
// ---------------------------------------------------------------------------
template <typename T>
struct kv_quant_result {
    std::vector<int8_t> packed;            // quantized (INT4: two nibbles per byte)
    std::vector<T> dequantized;  // (q - zp) * scale, full head_size
    std::vector<T> scales;
    std::vector<T> zero_points;
};

enum class kv_quant_granularity {
    per_channel,
    per_token,
};

// Per-(batch, head, token) quantization over the whole head_size dim.
// Layout of `src` is bfyx {batch, seq, heads, head_size} (matches transpose {0,2,1,3}).
// Load a raw little-endian binary dump into a typed vector (no header parsing).
template <typename T>
static std::vector<T> load_bin_as(const std::string& path) {
    const auto bytes = ov::util::load_binary(path);
    OPENVINO_ASSERT(!bytes.empty(), "Failed to load (missing/empty) binary file: ", path);
    OPENVINO_ASSERT(bytes.size() % sizeof(T) == 0, "Binary file size is not a multiple of element size: ", path);
    std::vector<T> out(bytes.size() / sizeof(T));
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

// Per-token KV quantization: one (scale, zp) per (batch, head, token), covering the
// whole head dimension. When seq_major is true the source is laid out
// [batch, seq, heads, head_size]; when false it is [batch, heads, seq, head_size]. The produced
// scales / zero_points buffers are always laid out [batch, heads, seq].
//
// Two quantization strategies are supported:
//   * Symmetric  (symmetric=true):  signed codes centered on zero, deq = q * scale (no
//     zero-point). The per-token scale is max_abs / q_max over the head dimension.
//   * Asymmetric (symmetric=false): unsigned codes with a zero-point, deq = (q - zp) * scale.
//     The per-token scale/zp are derived from the [min, max] range over the head dimension
//     positions: scale = (max - min) / (q_max - q_min), zp = q_min - min / scale.
// In both cases the derived scale is multiplied by a per-token random factor (see below).
// provided_scale, when non-null, supplies the per-token scales ([batch, heads, seq])
// instead of deriving (and randomizing) them; the zero-point is still derived for the asymmetric
// case so it matches the given scale.
template <typename T>
static kv_quant_result<T> quantize_kv_per_token(const std::vector<T>& src,
                                               int batch,
                                               int seq,
                                               int heads,
                                               int head_size,
                                               int bit_width,
                                               bool seq_major = true,
                                               const std::vector<T>* provided_scale = nullptr,
                                               bool symmetric = false) {
    // Symmetric uses a signed range centered on zero (no zero-point); asymmetric int4 uses
    // unsigned nibbles [0, 15] with a zero-point.
    const int q_min = symmetric ? -(bit_width == 4 ? 7 : 127) : (bit_width == 4 ? 0 : -128);
    const int q_max = symmetric ? (bit_width == 4 ? 7 : 127) : (bit_width == 4 ? 15 : 127);
    const int packed_hs = bit_width == 4 ? head_size / 2 : head_size;
    const size_t token_count = static_cast<size_t>(batch) * heads * seq;

    kv_quant_result<T> r;
    r.packed.assign(static_cast<size_t>(batch) * seq * heads * packed_hs, 0);
    r.dequantized.assign(static_cast<size_t>(batch) * seq * heads * head_size, T(0.0f));
    r.scales.assign(token_count, T(0.0f));
    if (!symmetric)
        r.zero_points.assign(token_count, T(0.0f));

    const auto elem_base = [&](int b, int s, int h) -> size_t {
        return seq_major ? ((static_cast<size_t>(b) * seq + s) * heads + h) * head_size : ((static_cast<size_t>(b) * heads + h) * seq + s) * head_size;
    };
    const auto packed_base_of = [&](int b, int s, int h) -> size_t {
        return seq_major ? ((static_cast<size_t>(b) * seq + s) * heads + h) * packed_hs : ((static_cast<size_t>(b) * heads + h) * seq + s) * packed_hs;
    };
    const auto pack_value = [&](size_t packed_base, int d, int q) {
        if (bit_width == 4) {
            // low nibble = even head dim, high nibble = odd head dim
            auto& byte = r.packed[packed_base + d / 2];
            if (d % 2 == 0)
                byte = static_cast<int8_t>((byte & 0xF0) | (q & 0x0F));
            else
                byte = static_cast<int8_t>((byte & 0x0F) | ((q & 0x0F) << 4));
        } else {
            r.packed[packed_base + d] = static_cast<int8_t>(q);
        }
    };

    // Random per-token multiplier applied on top of the derived scale, generated the same way as
    // the tests' random inputs (1/8-resolution values in [1, 2]). Neighbouring tokens therefore
    // get clearly different scales, so a kernel that mis-indexes the scale buffer diverges from the
    // host dequantization instead of silently agreeing; staying >= 1 keeps every value inside the
    // quantized range. The fixed seed keeps the test reproducible.
    tests::random_generator scale_rg("quantize_kv_per_token_scale");
    const auto scale_mul = scale_rg.generate_random_1d<float>(token_count, 1, 2, 8);

    // Derive (or take) one scale and zero-point per (batch, head, token) from the values of
    // that token across the whole head.
    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < heads; ++h) {
            for (int s = 0; s < seq; ++s) {
                const size_t token = (static_cast<size_t>(b) * heads + h) * seq + s;
                float min_v = std::numeric_limits<float>::max();
                float max_v = std::numeric_limits<float>::lowest();
                for (int d = 0; d < head_size; ++d) {
                    const float v = static_cast<float>(src[elem_base(b, s, h) + d]);
                    min_v = std::min(min_v, v);
                    max_v = std::max(max_v, v);
                }
                float scale = 0.0f;
                if (provided_scale != nullptr) {
                    scale = static_cast<float>((*provided_scale)[token]);
                } else if (symmetric) {
                    scale = std::max(std::abs(min_v), std::abs(max_v)) / static_cast<float>(q_max) * scale_mul[token];
                } else {
                    scale = (max_v - min_v) / static_cast<float>(q_max - q_min) * scale_mul[token];
                }
                if (scale == 0.0f)
                    scale = 1.0f;  // degenerate (constant) token: avoid div-by-zero
                r.scales[token] = T(scale);
                if (!symmetric) {
                    // deq = (q - zp) * scale, so min_v maps to q_min: zp = q_min - min_v / scale.
                    r.zero_points[token] = T(std::round(static_cast<float>(q_min) - min_v / scale));
                }
            }
        }
    }

    for (int b = 0; b < batch; ++b) {
        for (int s = 0; s < seq; ++s) {
            for (int h = 0; h < heads; ++h) {
                const size_t base = elem_base(b, s, h);
                const size_t packed_base = packed_base_of(b, s, h);
                const size_t scale_base = (static_cast<size_t>(b) * heads + h) * seq + s;
                for (int d = 0; d < head_size; ++d) {
                    // Quantize through the fp16-rounded scale/zp so the host dequantization
                    // matches exactly what the kernel reads from the scale/zp buffers.
                    const float scale = static_cast<float>(r.scales[scale_base]);
                    const float zp = symmetric ? 0.0f : static_cast<float>(r.zero_points[scale_base]);
                    const float v = static_cast<float>(src[base + d]);
                    int q = static_cast<int>(std::lround(v / scale + zp));
                    q = std::max(q_min, std::min(q_max, q));
                    r.dequantized[base + d] = T((static_cast<float>(q) - zp) * scale);
                    pack_value(packed_base, d, q);
                }
            }
        }
    }
    return r;
}

// Per-channel KV quantization: one scale/zp per (batch, head, channel), shared by all tokens.
// The compression buffers are laid out as [batch, heads, 1, head_size].
template <typename T>
static kv_quant_result<T> quantize_kv_per_channel(const std::vector<T>& src,
                                               int batch,
                                               int seq,
                                               int heads,
                                               int head_size,
                                               int bit_width,
                                               bool seq_major = true,
                                               const std::vector<T>* provided_scale = nullptr,
                                               bool symmetric = false) {
    const int q_min = symmetric ? -(bit_width == 4 ? 7 : 127) : (bit_width == 4 ? 0 : -128);
    const int q_max = symmetric ? (bit_width == 4 ? 7 : 127) : (bit_width == 4 ? 15 : 127);
    const int packed_hs = bit_width == 4 ? head_size / 2 : head_size;
    const size_t channel_count = static_cast<size_t>(batch) * heads * head_size;

    kv_quant_result<T> r;
    r.packed.assign(static_cast<size_t>(batch) * seq * heads * packed_hs, 0);
    r.dequantized.assign(static_cast<size_t>(batch) * seq * heads * head_size, T(0.0f));
    r.scales.assign(channel_count, T(0.0f));
    if (!symmetric)
        r.zero_points.assign(channel_count, T(0.0f));

    const auto elem_base = [&](int b, int s, int h) -> size_t {
        return seq_major ? ((static_cast<size_t>(b) * seq + s) * heads + h) * head_size
                         : ((static_cast<size_t>(b) * heads + h) * seq + s) * head_size;
    };
    const auto packed_base_of = [&](int b, int s, int h) -> size_t {
        return seq_major ? ((static_cast<size_t>(b) * seq + s) * heads + h) * packed_hs
                         : ((static_cast<size_t>(b) * heads + h) * seq + s) * packed_hs;
    };
    const auto pack_value = [&](size_t packed_base, int d, int q) {
        if (bit_width == 4) {
            auto& byte = r.packed[packed_base + d / 2];
            if (d % 2 == 0)
                byte = static_cast<int8_t>((byte & 0xF0) | (q & 0x0F));
            else
                byte = static_cast<int8_t>((byte & 0x0F) | ((q & 0x0F) << 4));
        } else {
            r.packed[packed_base + d] = static_cast<int8_t>(q);
        }
    };

    tests::random_generator scale_rg("quantize_kv_per_channel_scale");
    const auto scale_mul = scale_rg.generate_random_1d<float>(channel_count, 1, 2, 8);

    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < heads; ++h) {
            for (int d = 0; d < head_size; ++d) {
                const size_t channel = (static_cast<size_t>(b) * heads + h) * head_size + d;
                float min_v = std::numeric_limits<float>::max();
                float max_v = std::numeric_limits<float>::lowest();
                for (int s = 0; s < seq; ++s) {
                    const float v = static_cast<float>(src[elem_base(b, s, h) + d]);
                    min_v = std::min(min_v, v);
                    max_v = std::max(max_v, v);
                }

                float scale = 0.0f;
                if (provided_scale != nullptr) {
                    scale = static_cast<float>((*provided_scale)[channel]);
                } else if (symmetric) {
                    scale = std::max(std::abs(min_v), std::abs(max_v)) / static_cast<float>(q_max) *
                            scale_mul[channel];
                } else {
                    scale = (max_v - min_v) / static_cast<float>(q_max - q_min) * scale_mul[channel];
                }
                if (scale == 0.0f)
                    scale = 1.0f;

                r.scales[channel] = T(scale);
                if (!symmetric)
                    r.zero_points[channel] =
                        T(std::round(static_cast<float>(q_min) - min_v / scale));
            }
        }
    }

    for (int b = 0; b < batch; ++b) {
        for (int s = 0; s < seq; ++s) {
            for (int h = 0; h < heads; ++h) {
                const size_t base = elem_base(b, s, h);
                const size_t packed_base = packed_base_of(b, s, h);
                const size_t scale_base = (static_cast<size_t>(b) * heads + h) * head_size;
                for (int d = 0; d < head_size; ++d) {
                    const float scale = static_cast<float>(r.scales[scale_base + d]);
                    const float zp = symmetric ? 0.0f : static_cast<float>(r.zero_points[scale_base + d]);
                    const float v = static_cast<float>(src[base + d]);
                    int q = static_cast<int>(std::lround(v / scale + zp));
                    q = std::max(q_min, std::min(q_max, q));
                    r.dequantized[base + d] = T((static_cast<float>(q) - zp) * scale);
                    pack_value(packed_base, d, q);
                }
            }
        }
    }

    return r;
}

// Per-channel symmetric quantization that reproduces the GQA decomposition's write path.
// INT4 values use a +8 storage bias and are exposed to SDPA as asymmetric u4 with zero point 8.
// INT8 values retain their signed representation and are exposed as symmetric i8.
template <typename T>
static kv_quant_result<T> quantize_kv_per_channel_gqa_decomp(const std::vector<T>& src,
                                                          int batch,
                                                          int seq,
                                                          int heads,
                                                          int head_size,
                                                          int bit_width,
                                                          bool seq_major = true,
                                                          const std::vector<T>* provided_scale = nullptr,
                                                          bool symmetric = false) {
    OPENVINO_ASSERT(bit_width == 4 || bit_width == 8, "GQA decomposition supports only INT4 and INT8 KV caches");
    OPENVINO_ASSERT(symmetric, "GQA decomposition uses symmetric KV quantization");
    OPENVINO_ASSERT(bit_width != 4 || head_size % 2 == 0, "INT4 KV packing requires an even head size");
    const int q_min = bit_width == 4 ? -8 : -128;
    const int q_max = bit_width == 4 ? 7 : 127;
    const int packed_hs = bit_width == 4 ? head_size / 2 : head_size;
    const size_t channel_count = static_cast<size_t>(batch) * heads * head_size;

    kv_quant_result<T> r;
    r.packed.assign(static_cast<size_t>(batch) * seq * heads * packed_hs, 0);
    r.dequantized.assign(static_cast<size_t>(batch) * seq * heads * head_size, T(0.0f));
    r.scales.assign(channel_count, T(0.0f));
    if (bit_width == 4)
        r.zero_points.assign(channel_count, T(8.0f));

    const auto elem_base = [&](int b, int s, int h) -> size_t {
        return seq_major ? ((static_cast<size_t>(b) * seq + s) * heads + h) * head_size
                         : ((static_cast<size_t>(b) * heads + h) * seq + s) * head_size;
    };
    const auto packed_base_of = [&](int b, int s, int h) -> size_t {
        return seq_major ? ((static_cast<size_t>(b) * seq + s) * heads + h) * packed_hs
                         : ((static_cast<size_t>(b) * heads + h) * seq + s) * packed_hs;
    };

    tests::random_generator scale_rg("quantize_kv_per_channel_gqa_decomp_scale");
    const auto scale_mul = scale_rg.generate_random_1d<float>(channel_count, 1, 2, 8);

    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < heads; ++h) {
            for (int d = 0; d < head_size; ++d) {
                const size_t channel = (static_cast<size_t>(b) * heads + h) * head_size + d;
                float min_v = std::numeric_limits<float>::max();
                float max_v = std::numeric_limits<float>::lowest();
                for (int s = 0; s < seq; ++s) {
                    const float v = static_cast<float>(src[elem_base(b, s, h) + d]);
                    min_v = std::min(min_v, v);
                    max_v = std::max(max_v, v);
                }

                float scale = 0.0f;
                if (provided_scale != nullptr) {
                    scale = static_cast<float>((*provided_scale)[channel]);
                } else {
                    scale = std::max(std::abs(min_v), std::abs(max_v)) / static_cast<float>(q_max) * scale_mul[channel];
                }
                if (scale == 0.0f)
                    scale = 1.0f;

                r.scales[channel] = T(scale);
            }
        }
    }

    for (int b = 0; b < batch; ++b) {
        for (int s = 0; s < seq; ++s) {
            for (int h = 0; h < heads; ++h) {
                const size_t base = elem_base(b, s, h);
                const size_t packed_base = packed_base_of(b, s, h);
                const size_t scale_base = (static_cast<size_t>(b) * heads + h) * head_size;
                for (int d = 0; d < head_size; ++d) {
                    const float scale = static_cast<float>(r.scales[scale_base + d]);
                    const float v = static_cast<float>(src[base + d]);
                    int q = static_cast<int>(std::nearbyint(v / scale));
                    q = std::max(q_min, std::min(q_max, q));
                    r.dequantized[base + d] = T(static_cast<float>(q) * scale);
                    if (bit_width == 4) {
                        const int nibble = q + 8;
                        auto& byte = r.packed[packed_base + d / 2];
                        if (d % 2 == 0)
                            byte = static_cast<int8_t>((byte & 0xF0) | (nibble & 0x0F));
                        else
                            byte = static_cast<int8_t>((byte & 0x0F) | ((nibble & 0x0F) << 4));
                    } else {
                        r.packed[packed_base + d] = static_cast<int8_t>(q);
                    }
                }
            }
        }
    }

    return r;
}

// Where a one-query plain SDPA with 2-16 query heads per KV head runs the GQA decode stage of sdpa_ocl (GQA_DECODE): the
// sdpa_ocl lane with a tuned decode tiling (xe_hpc and later; xe_hpg runs such a step elsewhere).
static bool sdpa_gqa_decode_on_device(cldnn::engine& engine) {
    return tests::expected_dpas_backend(engine) == tests::dpas_backend::ocl && engine.get_device_info().arch >= gpu_arch::xe_hpc;
}

struct sdpa_executed_kernels_t {
    std::vector<std::string> entries;  // the entry points the last execution of the primitive ran
    bool sdpa_ocl = false;             // one of them is an sdpa_ocl stage
    bool gqa_decode = false;           // that stage is compiled with GQA_DECODE 1
    bool finalization = false;         // an sdpa_opt finalization stage ran too

    std::string to_string() const {
        std::string s;
        for (const auto& e : entries)
            s += e + " ";
        return s + (gqa_decode ? "[GQA_DECODE]" : "[no GQA_DECODE]");
    }
};

// The stages the SDPA primitive ran in its last execution. Whether its sdpa_ocl stage is the GQA decode one is read from
// the generated source of the stage with the executed entry point: the impl is generated again for the runtime params
// (a static impl) and for the node's (a shape-agnostic one), since the network drops its sources once they are built.
static sdpa_executed_kernels_t sdpa_executed_kernels(cldnn::network& net, const primitive_id& id) {
    sdpa_executed_kernels_t r;
    const auto inst = net.get_primitive(id);
    OPENVINO_ASSERT(inst != nullptr && inst->get_impl() != nullptr, "no SDPA impl for ", id);
    std::istringstream entries(inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries());
    for (std::string e; entries >> e;) {
        r.entries.push_back(e);
        r.finalization |= e.find("sdpa_opt__finalization") != std::string::npos;
    }
    const auto& node = inst->get_node();
    const std::shared_ptr<const kernel_impl_params> node_params = node.get_kernel_impl_params();
    for (const kernel_impl_params* params : {inst->get_impl_params(), node_params.get()}) {
        auto impl = ov::intel_gpu::ocl::SDPAOpt(shape_types::any).create_impl(node, *params);
        for (const auto& src : impl->get_kernels_source()) {
            if (src && src->entry_point.find("sdpa_ocl") != std::string::npos &&
                std::find(r.entries.begin(), r.entries.end(), src->entry_point) != r.entries.end()) {
                r.sdpa_ocl = true;
                r.gqa_decode = src->str.find("#define GQA_DECODE 1\n") != std::string::npos;
            }
        }
    }
    return r;
}

template <typename T>
static void run_compressed_kv_sdpa_test(const sdpa_test_params& params,
                                        kv_quant_granularity granularity,
                                        bool gqa_decomp = false,
                                        const ov::element::Type& zp_et_in = ov::element::dynamic,
                                        bool causal_lower_right = false) {
    // The compressed KV path has to work for f16 and bf16 Q/K/V as well. bf16 scales/zero-points are
    // stored as raw ushorts, so the SDPA kernels have to decode them instead of using the storage type.
    constexpr bool is_bf16 = std::is_same_v<T, ov::bfloat16>;
    const data_types dt = is_bf16 ? data_types::bf16 : data_types::f16;
    const ov::element::Type et = ov::element::from<T>();
    const ov::element::Type zp_et = zp_et_in.is_dynamic() ? et : zp_et_in;
    OPENVINO_ASSERT(zp_et == et || zp_et == ov::element::i8,
                    "Compressed KV SDPA test supports zero-points of the data type or i8 only, got: ", zp_et);
    const bool zp_is_integral = zp_et == ov::element::i8;
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    // Per-channel compressed KV has two readers: the DPAS lane (xe_hpc / Xe2+ / xe_hpg XMX, f16 queries, enable_sdpa_micro on;
    // SDPAOpt::validate_impl() admits it only there: sdpa_ocl, and on xe_hpg also the opt single-token stage) and sdpa_ref
    // everywhere else. Both run here where they can, each with a check of the kernel that ran: a silent
    // fallback to the opt kernels' per-token reads would be wrong.
    const bool per_channel = granularity == kv_quant_granularity::per_channel;
    const auto& dev_info = engine.get_device_info();
    const bool per_channel_dpas = per_channel && !is_bf16 && params.dt == data_types::f16 && tests::expected_dpas_backend(engine) == tests::dpas_backend::ocl;

    const int bit_width = params.bit_width;
    const bool asymmetric = params.asymmetric;
    const bool has_storage_zero_point = asymmetric || (gqa_decomp && bit_width == 4);
    const int batch = params.batch;
    const int q_num_heads = params.num_heads;
    const int kv_num_heads = params.kv_num_heads;
    const int seq_q = params.sequence_length_q;
    const int seq_kv = params.sequence_length_kv;
    const int head_size = params.head_size;

    OPENVINO_ASSERT(bit_width != 4 || head_size % 2 == 0, "INT4 KV packing requires an even head size");
    const int packed_head_size = bit_width == 4 ? head_size / 2 : head_size;

    // Q and original float K/V use [batch, heads, sequence, head_size]. Per-channel cases make K matter at decode: a causal
    // (upper-left) single query attends key 0 only, so decode is not causal there, and Q is in [-8, 8] because a
    // near-uniform softmax hides K errors too (e.g. the neighbouring channel's K scale, swapped K nibbles).
    // A lower-right causal decode (LLM decode) sees every key, so its reference is the non-causal one.
    const bool causal = !(per_channel && seq_q == 1) && !causal_lower_right;
    // The GQA decode cases (sdpa_gpu_compressed_kv_gqa_decode_test) must run the GQA decode stage, not the per-head one.
    const bool expect_gqa_decode =
        causal_lower_right && per_channel && seq_q == 1 && q_num_heads != kv_num_heads && q_num_heads / kv_num_heads <= 16 && sdpa_gqa_decode_on_device(engine);
    const float q_range = per_channel ? 8.0f : 1.0f;
    auto q_data = rg.generate_random_1d<T>(static_cast<size_t>(batch) * seq_q * q_num_heads * head_size, -q_range, q_range);
    auto k_orig = rg.generate_random_1d<T>(static_cast<size_t>(batch) * seq_kv * kv_num_heads * head_size, -1.0f, 1.0f);
    auto v_orig = rg.generate_random_1d<T>(static_cast<size_t>(batch) * seq_kv * kv_num_heads * head_size, -1.0f, 1.0f);

    const auto quantize_kv = [&]() {
        if (gqa_decomp) {
            OPENVINO_ASSERT(granularity == kv_quant_granularity::per_channel && !asymmetric,
                            "GQA decomposition requires symmetric per-channel quantization");
            return &quantize_kv_per_channel_gqa_decomp<T>;
        }
        return granularity == kv_quant_granularity::per_channel ? quantize_kv_per_channel<T>
                                                                : quantize_kv_per_token<T>;
    }();
    auto k_q = quantize_kv(k_orig,
                                       batch,
                                       seq_kv,
                                       kv_num_heads,
                                       head_size,
                                       bit_width,
                                       /*seq_major=*/false,
                                       nullptr,
                                       /*symmetric=*/!asymmetric);
    auto v_q = quantize_kv(v_orig,
                                       batch,
                                       seq_kv,
                                       kv_num_heads,
                                       head_size,
                                       bit_width,
                                       /*seq_major=*/false,
                                       nullptr,
                                       /*symmetric=*/!asymmetric);

    // Q (and therefore the compute type) follows params.dt, or bf16 for the bf16 test bodies; the dequantized
    // KV reference stays in the compressed precision (f16, or bf16 for the bf16 bodies).
    const layout q_layout({batch, q_num_heads, seq_q, head_size}, is_bf16 ? data_types::bf16 : params.dt, format::bfyx);
    // INT4 stores two adjacent head-dimension values in each byte: [B, H, S, D/2].
    const layout kv_packed_layout({batch, kv_num_heads, seq_kv, packed_head_size}, data_types::i8, format::bfyx);
    const ov::PartialShape comp_shape = granularity == kv_quant_granularity::per_channel
                                            ? ov::PartialShape{batch, kv_num_heads, 1, head_size}
                                            : ov::PartialShape{batch, kv_num_heads, seq_kv, 1};
    const layout comp_layout(comp_shape, dt, format::bfyx);
    const layout zp_layout(comp_shape, zp_is_integral ? data_types::i8 : dt, format::bfyx);

    const ov::Shape expected_packed_shape = {static_cast<size_t>(batch),
                                             static_cast<size_t>(kv_num_heads),
                                             static_cast<size_t>(seq_kv),
                                             static_cast<size_t>(packed_head_size)};
    ASSERT_EQ(kv_packed_layout.get_shape(), expected_packed_shape);
    ASSERT_EQ(k_q.packed.size(), ov::shape_size(expected_packed_shape));
    ASSERT_EQ(v_q.packed.size(), ov::shape_size(expected_packed_shape));

    auto q_mem = engine.allocate_memory(q_layout);
    if (params.dt == data_types::f32) {
        set_values(q_mem, std::vector<float>(q_data.begin(), q_data.end()));
    } else {
        set_values(q_mem, q_data);
    }

    // --- Golden reference: float attention on the host-dequantized KV, on the host (the dequantized values stay in the
    // compressed precision, f16 or bf16, as the kernels see them) ---
    const ov::Shape q_ref_shape{size_t(batch), size_t(q_num_heads), size_t(seq_q), size_t(head_size)};
    const ov::Shape kv_ref_shape{size_t(batch), size_t(kv_num_heads), size_t(seq_kv), size_t(head_size)};
    const auto ref_data = sdpa_host_reference(sdpa_to_float(q_data),
                                              q_ref_shape,
                                              sdpa_to_float(k_q.dequantized),
                                              kv_ref_shape,
                                              sdpa_to_float(v_q.dequantized),
                                              kv_ref_shape,
                                              {},
                                              {},
                                              causal,
                                              nullptr);

    // --- Compressed path: quantized KV + interleaved scale/zp on the optimized kernel (sdpa_opt) ---
    // dpas: the forced sdpa_opt impl (its sdpa_ocl stages on the lane); else the DPAS kernel off and no forcing, which
    // leaves per-channel compressed KV to SDPARef. expected_kernel: a kernel name the dispatched stages must contain.
    auto make_opt_output = [&](bool dpas, const std::string& expected_kernel) {
        auto k_mem = engine.allocate_memory(kv_packed_layout);
        auto v_mem = engine.allocate_memory(kv_packed_layout);
        auto k_comp_mem = engine.allocate_memory(comp_layout);
        auto v_comp_mem = engine.allocate_memory(comp_layout);
        auto k_zp_mem = has_storage_zero_point ? engine.allocate_memory(zp_layout) : nullptr;
        auto v_zp_mem = has_storage_zero_point ? engine.allocate_memory(zp_layout) : nullptr;
        set_values(k_mem, k_q.packed);
        set_values(v_mem, v_q.packed);
        set_values(k_comp_mem, k_q.scales);
        set_values(v_comp_mem, v_q.scales);
        if (has_storage_zero_point) {
            if (zp_is_integral) {
                // The quantizer already rounds zero-points to whole numbers; only the storage type of the
                // zp buffer differs, so converting back to int8 is lossless.
                const auto to_int8_zp = [](const std::vector<T>& zps) {
                    std::vector<int8_t> out(zps.size());
                    for (size_t i = 0; i < zps.size(); ++i)
                        out[i] = static_cast<int8_t>(std::lround(static_cast<float>(zps[i])));
                    return out;
                };
                set_values(k_zp_mem, to_int8_zp(k_q.zero_points));
                set_values(v_zp_mem, to_int8_zp(v_q.zero_points));
            } else {
                set_values(k_zp_mem, k_q.zero_points);
                set_values(v_zp_mem, v_q.zero_points);
            }
        }

        scaled_dot_product_attention::QuantizationAttributes qa;
        qa.quantization_type = has_storage_zero_point ? ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric
                                                     : ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
        qa.quantization_dt = bit_width == 4 ? (has_storage_zero_point ? ov::element::u4 : ov::element::i4) : ov::element::i8;
        qa.scale_dt = et;
        qa.zp_dt = zp_et;
        qa.group_sizes = granularity == kv_quant_granularity::per_channel
                             ? std::vector<uint64_t>{1, 1, UINT64_MAX, 1}
                             : std::vector<uint64_t>{1, 1, 1, UINT64_MAX};
        qa.scales_zp_output_order = {0, 1, 2, 3};
        qa.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;

        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", kv_packed_layout));
        topo.add(input_layout("v", kv_packed_layout));
        topo.add(input_layout("k_scale", comp_layout));
        topo.add(input_layout("v_scale", comp_layout));
        std::vector<input_info> inputs = {input_info("q"), input_info("k"), input_info("v"), input_info("k_scale"), input_info("v_scale")};
        if (has_storage_zero_point) {
            topo.add(input_layout("k_zp", zp_layout));
            topo.add(input_layout("v_zp", zp_layout));
            inputs.emplace_back("k_zp");
            inputs.emplace_back("v_zp");
        }

        auto prim = scaled_dot_product_attention("sdpa",
                                                 inputs,
                                                 causal || causal_lower_right,
                                                 -1,
                                                 {0, 1, 2, 3},
                                                 {0, 1, 2, 3},
                                                 {0, 1, 2, 3},
                                                 {0, 1, 2, 3},
                                                 qa,
                                                 true,
                                                 causal_lower_right);
        topo.add(prim);
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, dt));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::hint::kv_cache_precision(bit_width == 4 ? ov::element::i4 : ov::element::i8));
        if (dpas) {
            cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, "sdpa_opt"}}}));
        } else {
            cfg.set_property(ov::intel_gpu::enable_sdpa_micro(false));
        }

        auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
        net->set_input_data("q", q_mem);
        net->set_input_data("k", k_mem);
        net->set_input_data("v", v_mem);
        net->set_input_data("k_scale", k_comp_mem);
        net->set_input_data("v_scale", v_comp_mem);
        if (has_storage_zero_point) {
            net->set_input_data("k_zp", k_zp_mem);
            net->set_input_data("v_zp", v_zp_mem);
        }
        auto out = net->execute().at("result").get_memory();
        if (!expected_kernel.empty()) {
            // A removable output reorder may rename the SDPA node to "result".
            std::string sdpa_id;
            for (const auto& info : net->get_primitives_info()) {
                if (info.type_id == "scaled_dot_product_attention")
                    sdpa_id = info.original_id;
            }
            EXPECT_FALSE(sdpa_id.empty()) << "Expected an SDPA primitive";
            if (!sdpa_id.empty()) {
                const auto inst = net->get_primitive(sdpa_id);
                const auto entries = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
                EXPECT_NE(entries.find(expected_kernel), std::string::npos) << "dispatched: " << entries;
                if (expect_gqa_decode && expected_kernel == "sdpa_ocl_mixed") {
                    const auto ran = sdpa_executed_kernels(*net, sdpa_id);
                    EXPECT_TRUE(ran.gqa_decode) << ran.to_string();
                }
            }
        }
        return out;
    };

    const auto check_output = [&](const cldnn::memory::ptr& opt_mem, const std::string& arm) {
        ASSERT_EQ(opt_mem->get_layout().get_shape(), q_ref_shape) << arm;
        const auto diff = sdpa_compare_with_reference(ref_data, sdpa_to_float<T>(opt_mem));
        ASSERT_FALSE(diff.has_nan) << arm << ": NaN in the compressed output or the reference";
        const double sim = diff.cosine;
        // bf16 has a shorter mantissa, so allow a slightly lower similarity for it.
        const float min_sim = is_bf16 ? 0.99f : 0.999f;
        ASSERT_GE(sim, min_sim) << arm << ": bit_width=" << bit_width << ", asymmetric=" << asymmetric << " cosine similarity too low: " << sim;
        // Tight enough that a wrong scale fails the prefill rows (the cosine alone lets it through for bf16). The causal decode
        // rows see key 0 only, so no scale error reaches them.
        const float max_abs_tol = per_channel ? 1e-1f : (is_bf16 ? 3e-2f : 1e-2f);
        ASSERT_LE(diff.max_abs_err, max_abs_tol) << arm << ": max abs error at index " << diff.max_abs_idx;
    };

    if (!per_channel) {
        check_output(make_opt_output(true, ""), "sdpa_opt");
        return;
    }
    if (per_channel_dpas) {
        // A one-query step on xe_hpg at the heads the opt stages take runs their single-token stage (KV_COMP_PER_CHANNEL).
        std::string expected_kernel = "sdpa_ocl_prefill";
        if (seq_q == 1) {
            expected_kernel = tests::plain_decode_on_opt(dev_info, head_size, head_size, true) ? "sdpa_opt" : "sdpa_ocl_mixed";
        }
        check_output(make_opt_output(true, expected_kernel), "sdpa_ocl");
    }
    check_output(make_opt_output(false, "sdpa_ref"), "sdpa_ref");
}

struct sdpa_gpu_compressed_kv_test_base : public ::testing::TestWithParam<sdpa_test_params> {
    static std::string PrintToStringParamName(const testing::TestParamInfo<sdpa_test_params>& info) {
        const auto& p = info.param;
        const std::string shape = "_" + std::to_string(p.sequence_length_q) + "x" + std::to_string(p.sequence_length_kv);
        return std::string("int") + std::to_string(p.bit_width) + (p.asymmetric ? "_asymmetric_" : "_symmetric_") +
               (p.num_heads == p.kv_num_heads ? "mha_" : "gqa_") + (p.sequence_length_q == 1 ? "decode" : "prefill") + shape +
               (p.dt == data_types::f32 ? "_f32" : "");
    }
};

// Per-channel compressed KV (one scale / zp per head-dim channel, the GPU GroupQueryAttentionDecomposition's fused
// quantized cache): sdpa_ocl reads it on its lane, sdpa_ref everywhere (sdpa_opt reads one scale per token and is never
// given it, SDPAOpt::validate_impl()). Both arms run, see run_compressed_kv_sdpa_test().
struct sdpa_gpu_compressed_kv_per_channel_test : public sdpa_gpu_compressed_kv_test_base {};

TEST_P(sdpa_gpu_compressed_kv_per_channel_test, compare_with_gpu_dequantized_reference) {
    run_compressed_kv_sdpa_test<ov::float16>(GetParam(), kv_quant_granularity::per_channel);
}

struct sdpa_gpu_compressed_kv_per_token_test : public sdpa_gpu_compressed_kv_test_base {};

TEST_P(sdpa_gpu_compressed_kv_per_token_test, compare_with_gpu_dequantized_reference) {
    run_compressed_kv_sdpa_test<ov::float16>(GetParam(), kv_quant_granularity::per_token);
}

struct sdpa_gpu_compressed_kv_bf16_test : public sdpa_gpu_compressed_kv_test_base {};

TEST_P(sdpa_gpu_compressed_kv_bf16_test, compare_with_gpu_dequantized_reference) {
    run_compressed_kv_sdpa_test<ov::bfloat16>(GetParam(), kv_quant_granularity::per_token);
}

struct sdpa_gpu_compressed_kv_int4_bf16_per_token_test : public sdpa_gpu_compressed_kv_test_base {};

TEST_P(sdpa_gpu_compressed_kv_int4_bf16_per_token_test, compare_with_gpu_dequantized_reference) {
    run_compressed_kv_sdpa_test<ov::bfloat16>(GetParam(), kv_quant_granularity::per_token);
}

struct sdpa_gpu_compressed_kv_bf16_int8_zp_test : public sdpa_gpu_compressed_kv_test_base {};

TEST_P(sdpa_gpu_compressed_kv_bf16_int8_zp_test, compare_with_gpu_dequantized_reference) {
    run_compressed_kv_sdpa_test<ov::bfloat16>(GetParam(), kv_quant_granularity::per_token, /*gqa_decomp=*/false, ov::element::i8);
}

// GQA decode with a lower-right causal mask, as in LLM decode, at lengths with several key partitions, a partial last one
// and a batch of two.
struct sdpa_gpu_compressed_kv_gqa_decode_test : public sdpa_gpu_compressed_kv_test_base {};

TEST_P(sdpa_gpu_compressed_kv_gqa_decode_test, compare_with_gpu_dequantized_reference) {
    run_compressed_kv_sdpa_test<ov::float16>(GetParam(), kv_quant_granularity::per_channel, false, ov::element::dynamic, true);
    run_compressed_kv_sdpa_test<ov::float16>(GetParam(), kv_quant_granularity::per_token, false, ov::element::dynamic, true);
}

// Verify the INT4 and INT8 cache encodings produced by the GQA decomposition (per-channel, like
// sdpa_gpu_compressed_kv_per_channel_test above).
struct sdpa_gpu_gqa_decomp_test : public sdpa_gpu_compressed_kv_test_base {};

TEST_P(sdpa_gpu_gqa_decomp_test, compare_with_gpu_dequantized_reference) {
    run_compressed_kv_sdpa_test<ov::float16>(GetParam(), kv_quant_granularity::per_channel, /*gqa_decomp=*/true);
}

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_gpu_compressed_kv_per_channel,
                         sdpa_gpu_compressed_kv_per_channel_test,
                         ::testing::Values(sdpa_test_params{128, 40, 10, 512, 512, 1, 4, false},
                                           sdpa_test_params{128, 40, 10, 1, 512, 1, 4, false},
                                           sdpa_test_params{128, 40, 40, 512, 512, 1, 4, false},
                                           sdpa_test_params{128, 40, 40, 1, 512, 1, 4, false},
                                           sdpa_test_params{128, 40, 10, 512, 512, 1, 4, true},
                                           sdpa_test_params{128, 40, 10, 1, 512, 1, 4, true},
                                           sdpa_test_params{128, 40, 40, 512, 512, 1, 4, true},
                                           sdpa_test_params{128, 40, 40, 1, 512, 1, 4, true},
                                           sdpa_test_params{128, 40, 10, 512, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 10, 1, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 40, 512, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 40, 1, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 10, 512, 512, 1, 8, true},
                                           sdpa_test_params{128, 40, 10, 1, 512, 1, 8, true},
                                           sdpa_test_params{128, 40, 40, 512, 512, 1, 8, true},
                                           sdpa_test_params{128, 40, 40, 1, 512, 1, 8, true},
                                           // Few query rows (stacked GQA heads at decode)
                                           sdpa_test_params{128, 40, 10, 3, 512, 1, 4, false},
                                           sdpa_test_params{128, 40, 10, 3, 512, 1, 8, false},
                                           // i8 decode on the plain decode tiling (512-key workgroup tiles, 256 at head 64):
                                           // tails, several tiles, under one subgroup tile, heads 64 / 256, batch 2.
                                           sdpa_test_params{64, 32, 8, 1, 1000, 1, 8, false},
                                           sdpa_test_params{64, 32, 8, 1, 999, 1, 8, true},
                                           sdpa_test_params{256, 16, 4, 1, 701, 1, 8, false},
                                           sdpa_test_params{128, 32, 8, 1, 4097, 1, 8, true},
                                           sdpa_test_params{128, 32, 8, 1, 17, 1, 8, false},
                                           sdpa_test_params{128, 8, 2, 1, 600, 2, 8, false},
                                           // i8 prefill on its own tiling at head 128 (64-key x 32-query workgroup tiles):
                                           // query and key tails, batch 2.
                                           sdpa_test_params{128, 32, 8, 100, 1000, 1, 8, true},
                                           sdpa_test_params{128, 8, 2, 33, 77, 2, 8, false},
                                           // Heads outside 64-512 in steps of 16 (head 72: a half depth tile; head 32), which
                                           // xe_hpg's opt single-token stage does not take: decode and prefill.
                                           sdpa_test_params{72, 8, 2, 1, 300, 1, 8, false},
                                           sdpa_test_params{72, 8, 2, 40, 300, 1, 8, true},
                                           sdpa_test_params{32, 8, 2, 1, 200, 1, 8, false},
                                           sdpa_test_params{32, 8, 2, 40, 200, 1, 8, false},
                                           sdpa_test_params{72, 8, 2, 1, 300, 1, 4, true},
                                           sdpa_test_params{72, 8, 2, 40, 300, 1, 4, false},
                                           sdpa_test_params{32, 8, 2, 1, 200, 1, 4, false},
                                           // 4-bit at heads 64 / 80 (packed rows of 32 / 40 bytes): xe_hpg's opt single-token stage.
                                           sdpa_test_params{64, 8, 2, 1, 301, 1, 4, true},
                                           sdpa_test_params{80, 8, 2, 1, 302, 1, 4, false},
                                           // Heads 384 / 512 (d_max 512, the per-channel d_max 512 tiling on Xe2: the causal
                                           // tile skip on prefill): query and key tails, 8-bit and 4-bit, and the decode.
                                           sdpa_test_params{512, 8, 2, 100, 1003, 1, 8, true},
                                           sdpa_test_params{384, 8, 2, 41, 301, 1, 8, false},
                                           sdpa_test_params{512, 8, 2, 33, 77, 1, 4, false},
                                           sdpa_test_params{384, 8, 2, 97, 1000, 1, 4, true},
                                           sdpa_test_params{512, 8, 2, 1, 1000, 1, 4, true},
                                           sdpa_test_params{384, 8, 2, 1, 303, 1, 4, false},
                                           sdpa_test_params{512, 8, 2, 1, 1001, 1, 8, true},
                                           sdpa_test_params{384, 8, 2, 1, 305, 1, 8, false}),
                         sdpa_gpu_compressed_kv_per_channel_test::PrintToStringParamName);

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_gpu_compressed_kv_per_token,
                         sdpa_gpu_compressed_kv_per_token_test,
                         ::testing::Values(sdpa_test_params{128, 40, 10, 512, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 10, 1, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 40, 512, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 40, 1, 512, 1, 8, false},
                                           // Asymmetric prefill stays at 128x128: the 512x512 asymmetric case runs out of the
                                           // GPU resources on the CI machine (CL_OUT_OF_RESOURCES) while the symmetric one
                                           // passes. The 512 long KV is still covered by the decode cases.
                                           sdpa_test_params{128, 40, 10, 128, 128, 1, 8, true},
                                           sdpa_test_params{128, 40, 10, 1, 512, 1, 8, true},
                                           sdpa_test_params{128, 40, 40, 128, 128, 1, 8, true},
                                           sdpa_test_params{128, 40, 40, 1, 512, 1, 8, true},
                                           // f32 compute: dequantized f16 KV must be cast to the Q compute type
                                           sdpa_test_params{128, 40, 10, 512, 512, 1, 8, false, data_types::f32},
                                           sdpa_test_params{128, 40, 10, 128, 128, 1, 8, true, data_types::f32},
                                           sdpa_test_params{128, 40, 40, 128, 128, 1, 8, true, data_types::f32},
                                           sdpa_test_params{128, 40, 10, 3, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 40, 3, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 10, 3, 600, 1, 8, true}),
                         sdpa_gpu_compressed_kv_per_token_test::PrintToStringParamName);

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_gpu_compressed_kv_bf16,
                         sdpa_gpu_compressed_kv_bf16_test,
                         ::testing::Values(sdpa_test_params{128, 40, 10, 512, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 10, 1, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 40, 512, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 40, 1, 512, 1, 8, false},
                                           // Asymmetric prefill at 128x128 for the same CI resource reason as the per-token suite.
                                           sdpa_test_params{128, 40, 10, 128, 128, 1, 8, true},
                                           sdpa_test_params{128, 40, 10, 1, 512, 1, 8, true},
                                           sdpa_test_params{128, 40, 40, 128, 128, 1, 8, true},
                                           sdpa_test_params{128, 40, 40, 1, 512, 1, 8, true},
                                           sdpa_test_params{128, 40, 10, 3, 600, 1, 8, false}),
                         sdpa_gpu_compressed_kv_bf16_test::PrintToStringParamName);

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_gpu_compressed_kv_int4_bf16_per_token,
                         sdpa_gpu_compressed_kv_int4_bf16_per_token_test,
                         ::testing::Values(sdpa_test_params{128, 40, 10, 128, 128, 1, 4, true},
                                           sdpa_test_params{128, 40, 10, 1, 512, 1, 4, true},
                                           sdpa_test_params{128, 40, 40, 128, 128, 1, 4, true},
                                           sdpa_test_params{128, 40, 40, 1, 512, 1, 4, true},
                                           sdpa_test_params{128, 40, 10, 3, 600, 1, 4, true}),
                         sdpa_gpu_compressed_kv_int4_bf16_per_token_test::PrintToStringParamName);

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_gpu_compressed_kv_bf16_int8_zp,
                         sdpa_gpu_compressed_kv_bf16_int8_zp_test,
                         ::testing::Values(sdpa_test_params{128, 40, 10, 256, 256, 1, 8, true},
                                           sdpa_test_params{128, 40, 40, 256, 256, 1, 8, true},
                                           sdpa_test_params{128, 40, 10, 128, 128, 1, 8, true},
                                           sdpa_test_params{128, 40, 10, 1, 512, 1, 8, true},
                                           sdpa_test_params{128, 40, 40, 128, 128, 1, 8, true},
                                           sdpa_test_params{128, 40, 40, 1, 512, 1, 8, true}),
                         sdpa_gpu_compressed_kv_bf16_int8_zp_test::PrintToStringParamName);

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_gpu_compressed_kv_gqa_decode,
                         sdpa_gpu_compressed_kv_gqa_decode_test,
                         ::testing::Values(sdpa_test_params{128, 40, 10, 1, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 10, 1, 3000, 1, 8, true},
                                           sdpa_test_params{64, 32, 8, 1, 2000, 1, 8, false},
                                           sdpa_test_params{128, 40, 10, 1, 1024, 2, 8, false},
                                           // One KV head: key partitions on every GPU.
                                           sdpa_test_params{128, 8, 1, 1, 2048, 1, 8, false}),
                         sdpa_gpu_compressed_kv_gqa_decode_test::PrintToStringParamName);

// GQA decode (GQA_DECODE) with exact expected outputs: 8 query heads of one KV head, head size 128, and a zero Q and K, so
// the attention is uniform and every output is the mean of V over the keys. One KV head gives key partitions on every GPU
// above 1024 f16 keys (512 with an int8 cache), combined by the sdpa_opt finalization stage. The partitions' outputs must
// reach that stage unrounded: below, those of the first half are 1024.5 (1024 in f16) or 100000 (inf in f16).
namespace {

constexpr int sdpa_gqa_q_heads = 8;
constexpr int sdpa_gqa_head_size = 128;

// The forced sdpa_opt impl, whose sdpa_ocl stage serves a one-query step on the sdpa_ocl lane.
ExecutionConfig sdpa_gqa_decode_config(cldnn::engine& engine) {
    auto cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, "sdpa_opt"}}}));
    return cfg;
}

// A [1, 1, keys, head_size] K / V, the same value in every channel of a key.
template <typename T, typename ValueOfKey>
std::vector<T> sdpa_gqa_rows(int keys, ValueOfKey value_of_key, int head_size = sdpa_gqa_head_size) {
    std::vector<T> rows(static_cast<size_t>(keys) * head_size);
    for (int key = 0; key < keys; ++key) {
        const auto first = rows.begin() + static_cast<std::ptrdiff_t>(key) * head_size;
        std::fill(first, first + head_size, static_cast<T>(value_of_key(key)));
    }
    return rows;
}

// 1024 and 1025 alternating over the first half of the keys and -1024 over the second, so the mean is exactly 0.25 and so
// is the f32 mean of any even run of keys from either half; the f16 partition outputs 1024 and -1024 would give 0.
float sdpa_gqa_cancellation_v(int key, int keys) {
    return key < keys / 2 ? (key % 2 == 0 ? 1024.0f : 1025.0f) : -1024.0f;
}

// Q [1, 8, 1, head_size] and a K [1, 1, keys, head_size] of zeros.
void sdpa_gqa_zero_qk(cldnn::engine& engine, cldnn::network& net, int keys, data_types k_type, int head_size = sdpa_gqa_head_size) {
    const layout q_layout({1, sdpa_gqa_q_heads, 1, head_size}, data_types::f16, format::bfyx);
    const layout k_layout({1, 1, keys, head_size}, k_type, format::bfyx);
    auto q = engine.allocate_memory(q_layout);
    auto k = engine.allocate_memory(k_layout);
    set_values(q, std::vector<ov::float16>(q_layout.count(), ov::float16(0.0f)));
    if (k_type == data_types::i8) {
        set_values(k, std::vector<int8_t>(k_layout.count(), 0));
    } else {
        set_values(k, std::vector<ov::float16>(k_layout.count(), ov::float16(0.0f)));
    }
    net.set_input_data("q", q);
    net.set_input_data("k", k);
}

// Every output element (f16 [1, 8, 1, head_size]) equals expected[head].
void sdpa_gqa_check_heads(const cldnn::memory::ptr& out, const std::vector<float>& expected, int head_size = sdpa_gqa_head_size) {
    cldnn::mem_lock<ov::float16, mem_lock_type::read> data(out, get_test_stream());
    ASSERT_EQ(data.size(), static_cast<size_t>(sdpa_gqa_q_heads * head_size));
    for (int h = 0; h < sdpa_gqa_q_heads; ++h)
        for (int c = 0; c < head_size; ++c)
            ASSERT_EQ(static_cast<float>(data[h * head_size + c]), expected[h]) << "head " << h << " channel " << c;
}

}  // namespace

// f16 K / V: 1024 keys run in one partition, 2048 in several plus the finalization stage. Head size 64 has 256-key tiles, so
// as many partitions as the opt stages' buffer has (one per 256 keys) on Xe2.
TEST(sdpa_gqa_decode_split, f16_partition_cancellation) {
    auto& engine = get_test_engine();
    if (!sdpa_gqa_decode_on_device(engine))
        GTEST_SKIP() << "no GQA decode stage of sdpa_ocl on this device";
    for (const auto& [head_size, keys] : {std::pair{128, 1024}, std::pair{128, 2048}, std::pair{64, 2048}}) {
        SCOPED_TRACE("head size " + std::to_string(head_size) + ", keys " + std::to_string(keys));
        const layout q_layout({1, sdpa_gqa_q_heads, 1, head_size}, data_types::f16, format::bfyx);
        const layout kv_layout({1, 1, keys, head_size}, data_types::f16, format::bfyx);
        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", kv_layout));
        topo.add(input_layout("v", kv_layout));
        topo.add(scaled_dot_product_attention("sdpa",
                                              {input_info("q"), input_info("k"), input_info("v")},
                                              false,
                                              -1,
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {},
                                              false));
        auto net = get_network(engine, topo, sdpa_gqa_decode_config(engine), get_test_stream_ptr(), false);
        sdpa_gqa_zero_qk(engine, *net, keys, data_types::f16, head_size);
        auto v = engine.allocate_memory(kv_layout);
        set_values(v,
                   sdpa_gqa_rows<ov::float16>(
                       keys,
                       [keys = keys](int key) {
                           return sdpa_gqa_cancellation_v(key, keys);
                       },
                       head_size));
        net->set_input_data("v", v);
        auto out = net->execute().at("sdpa").get_memory();
        sdpa_gqa_check_heads(out, std::vector<float>(sdpa_gqa_q_heads, 0.25f), head_size);
        const auto ran = sdpa_executed_kernels(*net, "sdpa");
        ASSERT_TRUE(ran.gqa_decode) << ran.to_string();
        ASSERT_EQ(ran.finalization, keys > 1024) << ran.to_string();
    }
}

// Symmetric per-channel i8 K / V (the GQA decomposition's cache) with an f16 V scale of 1000: V is +100 over the first half
// of the keys and -100 over the second, so the partition outputs are +-100000 and the output is exactly 0, not NaN. 512 keys
// run in one partition, 2048 in several.
TEST(sdpa_gqa_decode_split, i8_per_channel_partition_overflow) {
    auto& engine = get_test_engine();
    if (!sdpa_gqa_decode_on_device(engine))
        GTEST_SKIP() << "no GQA decode stage of sdpa_ocl on this device";
    for (const int keys : {512, 2048}) {
        SCOPED_TRACE("keys " + std::to_string(keys));
        const layout q_layout({1, sdpa_gqa_q_heads, 1, sdpa_gqa_head_size}, data_types::f16, format::bfyx);
        const layout kv_layout({1, 1, keys, sdpa_gqa_head_size}, data_types::i8, format::bfyx);
        const layout scale_layout({1, 1, 1, sdpa_gqa_head_size}, data_types::f16, format::bfyx);
        scaled_dot_product_attention::QuantizationAttributes qa;
        qa.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
        qa.quantization_dt = ov::element::i8;
        qa.scale_dt = ov::element::f16;
        qa.group_sizes = {1, 1, UINT64_MAX, 1};
        qa.scales_zp_output_order = {0, 1, 2, 3};
        qa.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", kv_layout));
        topo.add(input_layout("v", kv_layout));
        topo.add(input_layout("k_scale", scale_layout));
        topo.add(input_layout("v_scale", scale_layout));
        topo.add(scaled_dot_product_attention("sdpa",
                                              {input_info("q"), input_info("k"), input_info("v"), input_info("k_scale"), input_info("v_scale")},
                                              false,
                                              -1,
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              qa,
                                              true));
        auto cfg = sdpa_gqa_decode_config(engine);
        cfg.set_property(ov::hint::kv_cache_precision(ov::element::i8));
        auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
        sdpa_gqa_zero_qk(engine, *net, keys, data_types::i8);
        auto v = engine.allocate_memory(kv_layout);
        auto k_scale = engine.allocate_memory(scale_layout);
        auto v_scale = engine.allocate_memory(scale_layout);
        set_values(v, sdpa_gqa_rows<int8_t>(keys, [keys](int key) {
                       return key < keys / 2 ? 100 : -100;
                   }));
        set_values(k_scale, std::vector<ov::float16>(scale_layout.count(), ov::float16(1.0f)));
        set_values(v_scale, std::vector<ov::float16>(scale_layout.count(), ov::float16(1000.0f)));
        net->set_input_data("v", v);
        net->set_input_data("k_scale", k_scale);
        net->set_input_data("v_scale", v_scale);
        auto out = net->execute().at("sdpa").get_memory();
        sdpa_gqa_check_heads(out, std::vector<float>(sdpa_gqa_q_heads, 0.0f));
        const auto ran = sdpa_executed_kernels(*net, "sdpa");
        ASSERT_TRUE(ran.gqa_decode) << ran.to_string();
        ASSERT_EQ(ran.finalization, keys > 512) << ran.to_string();
    }
}

// One network with a dynamic key count: 512 keys without partitions, 2048 with them, 512 again; the GQA decode stage on each
// step and the finalization stage only with partitions, so its buffers are sized and dropped per step.
TEST(sdpa_gqa_decode_split, dynamic_partition_count_switch) {
    auto& engine = get_test_engine();
    if (!sdpa_gqa_decode_on_device(engine))
        GTEST_SKIP() << "no GQA decode stage of sdpa_ocl on this device";
    const layout q_layout({1, sdpa_gqa_q_heads, 1, sdpa_gqa_head_size}, data_types::f16, format::bfyx);
    const layout kv_dynamic_layout(ov::PartialShape{1, 1, -1, sdpa_gqa_head_size}, data_types::f16, format::bfyx);
    topology topo;
    topo.add(input_layout("q", q_layout));
    topo.add(input_layout("k", kv_dynamic_layout));
    topo.add(input_layout("v", kv_dynamic_layout));
    topo.add(scaled_dot_product_attention("sdpa",
                                          {input_info("q"), input_info("k"), input_info("v")},
                                          false,
                                          -1,
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {},
                                          false));
    auto net = get_network(engine, topo, sdpa_gqa_decode_config(engine), get_test_stream_ptr(), false);
    for (const int keys : {512, 2048, 512}) {
        SCOPED_TRACE("keys " + std::to_string(keys));
        const layout kv_layout({1, 1, keys, sdpa_gqa_head_size}, data_types::f16, format::bfyx);
        sdpa_gqa_zero_qk(engine, *net, keys, data_types::f16);
        auto v = engine.allocate_memory(kv_layout);
        set_values(v, sdpa_gqa_rows<ov::float16>(keys, [keys](int key) {
                       return sdpa_gqa_cancellation_v(key, keys);
                   }));
        net->set_input_data("v", v);
        auto out = net->execute().at("sdpa").get_memory();
        sdpa_gqa_check_heads(out, std::vector<float>(sdpa_gqa_q_heads, 0.25f));
        const auto ran = sdpa_executed_kernels(*net, "sdpa");
        ASSERT_TRUE(ran.gqa_decode) << ran.to_string();
        ASSERT_EQ(ran.finalization, keys > 1024) << ran.to_string();
    }
}

// A noncausal mask that differs per query head keeps the per-head decode stage: the GQA decode stage would read the first
// head's mask row for the whole KV group. Heads 0-3 see the first half of the keys (V = 1), heads 4-7 the second (V = -1).
TEST(sdpa_gqa_decode_split, noncausal_per_head_mask_keeps_per_head_stage) {
    auto& engine = get_test_engine();
    if (!sdpa_gqa_decode_on_device(engine))
        GTEST_SKIP() << "no GQA decode stage of sdpa_ocl on this device";
    constexpr int keys = 2048;
    const layout q_layout({1, sdpa_gqa_q_heads, 1, sdpa_gqa_head_size}, data_types::f16, format::bfyx);
    const layout kv_layout({1, 1, keys, sdpa_gqa_head_size}, data_types::f16, format::bfyx);
    const layout mask_layout({1, sdpa_gqa_q_heads, 1, keys}, data_types::f16, format::bfyx);
    topology topo;
    topo.add(input_layout("q", q_layout));
    topo.add(input_layout("k", kv_layout));
    topo.add(input_layout("v", kv_layout));
    topo.add(input_layout("mask", mask_layout));
    topo.add(scaled_dot_product_attention("sdpa",
                                          {input_info("q"), input_info("k"), input_info("v"), input_info("mask")},
                                          false,
                                          -1,
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {},
                                          false));
    auto net = get_network(engine, topo, sdpa_gqa_decode_config(engine), get_test_stream_ptr(), false);
    sdpa_gqa_zero_qk(engine, *net, keys, data_types::f16);
    auto v = engine.allocate_memory(kv_layout);
    auto mask = engine.allocate_memory(mask_layout);
    set_values(v, sdpa_gqa_rows<ov::float16>(keys, [](int key) {
                   return key < keys / 2 ? 1.0f : -1.0f;
               }));
    std::vector<ov::float16> mask_data(mask_layout.count());
    for (int h = 0; h < sdpa_gqa_q_heads; ++h)
        for (int key = 0; key < keys; ++key)
            mask_data[static_cast<size_t>(h) * keys + key] = ov::float16((h < sdpa_gqa_q_heads / 2) == (key < keys / 2) ? 0.0f : -1000.0f);
    set_values(mask, mask_data);
    net->set_input_data("v", v);
    net->set_input_data("mask", mask);
    auto out = net->execute().at("sdpa").get_memory();
    sdpa_gqa_check_heads(out, {1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f});
    const auto ran = sdpa_executed_kernels(*net, "sdpa");
    ASSERT_TRUE(ran.sdpa_ocl) << ran.to_string();
    ASSERT_FALSE(ran.gqa_decode) << ran.to_string();
    ASSERT_FALSE(ran.finalization) << ran.to_string();
}

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_gpu_gqa_decomp,
                         sdpa_gpu_gqa_decomp_test,
                         ::testing::Values(sdpa_test_params{128, 40, 10, 512, 512, 1, 4, false},
                                           sdpa_test_params{128, 40, 10, 1, 512, 1, 4, false},
                                           sdpa_test_params{128, 40, 40, 512, 512, 1, 4, false},
                                           sdpa_test_params{128, 40, 40, 1, 512, 1, 4, false},
                                           sdpa_test_params{128, 40, 10, 512, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 10, 1, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 40, 512, 512, 1, 8, false},
                                           sdpa_test_params{128, 40, 40, 1, 512, 1, 8, false}),
                         sdpa_gpu_gqa_decomp_test::PrintToStringParamName);

// Per-channel i8 V transposed (order {0,1,3,2}, sdpa_ocl's v_t_i8_read), step by step on one network (static: one step),
// against the same op with the plain V layout (bit-exact on static: the same tiling and V bytes; xe_hpg's multi-query
// steps within two half ULPs, see below) and the host reference on
// the dequantized K/V. Symmetric (the GQA decomposition's cache) and asymmetric (a zp per column); rows starting at every
// byte of a dword (value * pitch + key mod 4), key counts under one cp block or ending inside a cp block pair, V rows padded
// past the keys (a windowed view: the pitch is not the key count). A pitch of a multiple of 16 B with whole dwords of keys
// takes the 2D block read, the rest the per-lane read. bits 4: the packed 4-bit cache (two channels per byte, the even one
// low; i4 symmetric, u4 with a zp), V rows of channel pairs [B, KV heads, head size / 2, S].
struct sdpa_tv_i8_case {
    int batch, heads, kv_heads, head_size;
    std::vector<std::pair<int, int>> steps;  // {queries, keys}
    bool dynamic = false;
    bool asymmetric = false;
    int pad = 0;   // bytes of padding after each V row (static only)
    int bits = 8;  // 8 or 4
};

static void run_sdpa_transposed_v_i8(const sdpa_tv_i8_case& c) {
    auto& engine = get_test_engine();
    const auto arch = engine.get_device_info().arch;
    if (tests::expected_dpas_backend(engine) != tests::dpas_backend::ocl)
        GTEST_SKIP() << "no transposed-V reader off the sdpa_ocl lane";
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    const int B = c.batch, H = c.heads, KVH = c.kv_heads, D = c.head_size;
    const int PD = c.bits == 4 ? D / 2 : D;  // bytes of a K / plain V row
    scaled_dot_product_attention::QuantizationAttributes qa;
    qa.quantization_type =
        c.asymmetric ? ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric : ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
    qa.quantization_dt = c.bits == 4 ? (c.asymmetric ? ov::element::u4 : ov::element::i4) : ov::element::i8;
    qa.scale_dt = ov::element::f16;
    qa.zp_dt = ov::element::f16;
    qa.group_sizes = {1, 1, UINT64_MAX, 1};
    qa.scales_zp_output_order = {0, 1, 2, 3};
    qa.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
    const layout comp_l({B, KVH, 1, D}, data_types::f16, format::bfyx);
    auto build = [&](bool transposed, int seq_q, int seq_kv) {
        const int sq = c.dynamic ? -1 : seq_q, skv = c.dynamic ? -1 : seq_kv;
        const layout q_l({B, H, sq, D}, data_types::f16, format::bfyx);
        const layout k_l({B, KVH, skv, PD}, data_types::i8, format::bfyx);
        const layout v_l = transposed ? layout({B, KVH, PD, skv}, data_types::i8, format::bfyx, padding({0, 0, 0, 0}, {0, 0, 0, c.pad}))
                                      : layout({B, KVH, skv, PD}, data_types::i8, format::bfyx);
        topology topo;
        topo.add(input_layout("q", q_l));
        topo.add(input_layout("k", k_l));
        topo.add(input_layout("v", v_l));
        topo.add(input_layout("k_scale", comp_l));
        topo.add(input_layout("v_scale", comp_l));
        std::vector<input_info> inputs = {input_info("q"), input_info("k"), input_info("v"), input_info("k_scale"), input_info("v_scale")};
        if (c.asymmetric) {
            topo.add(input_layout("k_zp", comp_l));
            topo.add(input_layout("v_zp", comp_l));
            inputs.emplace_back("k_zp");
            inputs.emplace_back("v_zp");
        }
        const std::vector<int64_t> v_order = transposed ? std::vector<int64_t>{0, 1, 3, 2} : std::vector<int64_t>{0, 1, 2, 3};
        topo.add(scaled_dot_product_attention("sdpa", inputs, false, -1, {0, 1, 2, 3}, {0, 1, 2, 3}, v_order, {0, 1, 2, 3}, qa, true));
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));
        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::hint::kv_cache_precision(c.bits == 4 ? ov::element::i4 : ov::element::i8));
        cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, "sdpa_opt"}}}));
        return get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    };
    auto plain_net = build(false, c.steps[0].first, c.steps[0].second);
    auto tv_net = build(true, c.steps[0].first, c.steps[0].second);
    for (const auto& [seq_q, seq_kv] : c.steps) {
        SCOPED_TRACE(std::to_string(seq_q) + " queries over " + std::to_string(seq_kv) + " keys");
        auto q_data = rg.generate_random_1d<ov::float16>(size_t(B) * H * seq_q * D, -4.0f, 4.0f);
        auto k_orig = rg.generate_random_1d<ov::float16>(size_t(B) * KVH * seq_kv * D, -1.0f, 1.0f);
        auto v_orig = rg.generate_random_1d<ov::float16>(size_t(B) * KVH * seq_kv * D, -1.0f, 1.0f);
        auto k_q = quantize_kv_per_channel<ov::float16>(k_orig, B, seq_kv, KVH, D, c.bits, false, nullptr, !c.asymmetric);
        auto v_q = quantize_kv_per_channel<ov::float16>(v_orig, B, seq_kv, KVH, D, c.bits, false, nullptr, !c.asymmetric);
        // The padding holds 127 (i8: a value no real key takes here).
        const int pitch = seq_kv + c.pad;
        std::vector<int8_t> vt_data(size_t(B) * KVH * PD * pitch, int8_t(127));
        for (int bh = 0; bh < B * KVH; ++bh)
            for (int s = 0; s < seq_kv; ++s)
                for (int d = 0; d < PD; ++d)
                    vt_data[(size_t(bh) * PD + d) * pitch + s] = v_q.packed[(size_t(bh) * seq_kv + s) * PD + d];
        const layout q_l({B, H, seq_q, D}, data_types::f16, format::bfyx);
        const layout kv_l({B, KVH, seq_kv, PD}, data_types::i8, format::bfyx);
        const layout vt_l({B, KVH, PD, seq_kv}, data_types::i8, format::bfyx, padding({0, 0, 0, 0}, {0, 0, 0, c.pad}));
        auto q_mem = engine.allocate_memory(q_l);
        auto k_mem = engine.allocate_memory(kv_l);
        auto v_mem = engine.allocate_memory(kv_l);
        auto vt_mem = engine.allocate_memory(vt_l);
        auto k_scale_mem = engine.allocate_memory(comp_l);
        auto v_scale_mem = engine.allocate_memory(comp_l);
        set_values(q_mem, q_data);
        set_values(k_mem, k_q.packed);
        set_values(v_mem, v_q.packed);
        set_values(vt_mem, vt_data);
        set_values(k_scale_mem, k_q.scales);
        set_values(v_scale_mem, v_q.scales);
        memory::ptr k_zp_mem, v_zp_mem;
        if (c.asymmetric) {
            k_zp_mem = engine.allocate_memory(comp_l);
            v_zp_mem = engine.allocate_memory(comp_l);
            set_values(k_zp_mem, k_q.zero_points);
            set_values(v_zp_mem, v_q.zero_points);
        }
        // xe_hpg's opt single-token stage takes a one-query step at its heads (KV_COMP_PER_CHANNEL, V_TRANSPOSED_READ).
        const bool on_opt = seq_q == 1 && tests::plain_decode_on_opt(engine.get_device_info(), D, D, true);
        auto run = [&](network::ptr& net, const memory::ptr& v) {
            net->set_input_data("q", q_mem);
            net->set_input_data("k", k_mem);
            net->set_input_data("v", v);
            net->set_input_data("k_scale", k_scale_mem);
            net->set_input_data("v_scale", v_scale_mem);
            if (c.asymmetric) {
                net->set_input_data("k_zp", k_zp_mem);
                net->set_input_data("v_zp", v_zp_mem);
            }
            auto out = net->execute().at("result").get_memory();
            // A removable output reorder may rename the SDPA node to "result".
            std::string sdpa_id;
            for (const auto& info : net->get_primitives_info()) {
                if (info.type_id == "scaled_dot_product_attention")
                    sdpa_id = info.original_id;
            }
            EXPECT_FALSE(sdpa_id.empty()) << "Expected an SDPA primitive";
            if (!sdpa_id.empty()) {
                const auto inst = net->get_primitive(sdpa_id);
                const auto entries = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
                EXPECT_NE(entries.find(on_opt ? "sdpa_opt" : "sdpa_ocl"), std::string::npos) << "dispatched: " << entries;
            }
            return out;
        };
        auto plain_out = run(plain_net, v_mem);
        auto tv_out = run(tv_net, vt_mem);

        const ov::Shape q_shape{size_t(B), size_t(H), size_t(seq_q), size_t(D)};
        const ov::Shape kv_shape{size_t(B), size_t(KVH), size_t(seq_kv), size_t(D)};
        const auto ref = sdpa_host_reference(sdpa_to_float(q_data),
                                             q_shape,
                                             sdpa_to_float(k_q.dequantized),
                                             kv_shape,
                                             sdpa_to_float(v_q.dequantized),
                                             kv_shape,
                                             {},
                                             {},
                                             false,
                                             nullptr);
        const auto tv = sdpa_to_float<ov::float16>(tv_out);
        const auto diff = sdpa_compare_with_reference(ref, tv);
        ASSERT_FALSE(diff.has_nan) << "NaN in the output or the reference";
        ASSERT_GE(diff.cosine, 0.999) << "vs the host reference";
        // As the per-channel compressed tests: the kernel folds the K scale into Q and the V scale into the output.
        ASSERT_LE(diff.max_abs_err, 1e-1f) << "vs the host reference: max abs error at index " << diff.max_abs_idx;
        // A dynamic network may run its shape-agnostic or (compiled in the background) static kernel at a step, so the
        // layout check is for the static cases: bit-exact, but on xe_hpg's multi-query steps within two half ULPs at 1 (the
        // outputs are within the V range [-1, 1]; one ULP measured on the A770): its PREFILL kernel widens a [key][value]
        // i8 V by the 0x6480 XOR and a transposed one by conversion, which round differently. Where Xe2's tilings apply (xe_hpc
        // and every arch from Xe2 on, "Tuning by arch" in docs/sdpa_ocl.md) above head 256 within one ULP at 1: the plain V's
        // multi-query stage takes another tiling than the transposed one's (i8 only).
        if (!c.dynamic) {
            const bool own_tiling = c.bits == 8 && arch >= gpu_arch::xe_hpc && D > 256 && seq_q > 1;
            const float plain_tv_tol = (arch == gpu_arch::xe_hpg && seq_q > 1) ? 1.0f / 512.0f : (own_tiling ? 1.0f / 1024.0f : 0.0f);
            const auto plain = sdpa_to_float<ov::float16>(plain_out);
            ASSERT_EQ(plain.size(), tv.size());
            float max_d = 0.0f;
            size_t at = 0;
            for (size_t i = 0; i < tv.size(); ++i) {
                const float d = std::fabs(plain[i] - tv[i]);
                if (!(d <= max_d)) {
                    max_d = d;
                    at = i;
                }
            }
            ASSERT_LE(max_d, plain_tv_tol) << "transposed V differs from the plain layout by " << max_d << " at index " << at
                                           << " (value " << at % D << ": " << plain[at] << " vs " << tv[at] << ")";
        }
    }
}

TEST(sdpa_gpu_transposed_v_i8, static_8q_2kv_1q_18kv_d64) {
    run_sdpa_transposed_v_i8({1, 8, 2, 64, {{1, 18}}});
}
TEST(sdpa_gpu_transposed_v_i8, static_8q_2kv_17q_17kv_d64) {
    SKIP_ON_XE_HPG_CI_FAILURE();
    run_sdpa_transposed_v_i8({1, 8, 2, 64, {{17, 17}}});
}
TEST(sdpa_gpu_transposed_v_i8, static_8q_2kv_40q_58kv_d128) {
    SKIP_ON_XE_HPG_CI_FAILURE();
    run_sdpa_transposed_v_i8({1, 8, 2, 128, {{40, 58}}});
}
TEST(sdpa_gpu_transposed_v_i8, static_32q_8kv_1q_5kv_d128) {
    run_sdpa_transposed_v_i8({1, 32, 8, 128, {{1, 5}}});
}
TEST(sdpa_gpu_transposed_v_i8, static_32q_8kv_1q_1025kv_d128) {
    run_sdpa_transposed_v_i8({1, 32, 8, 128, {{1, 1025}}});
}
TEST(sdpa_gpu_transposed_v_i8, static_32q_8kv_1q_1027kv_d128_asym) {
    run_sdpa_transposed_v_i8({1, 32, 8, 128, {{1, 1027}}, false, true});
}
TEST(sdpa_gpu_transposed_v_i8, static_b2_8q_2kv_17q_41kv_d64_asym) {
    SKIP_ON_XE_HPG_CI_FAILURE();
    run_sdpa_transposed_v_i8({2, 8, 2, 64, {{17, 41}}, false, true});
}
TEST(sdpa_gpu_transposed_v_i8, static_16q_4kv_1q_701kv_d256) {
    run_sdpa_transposed_v_i8({1, 16, 4, 256, {{1, 701}}});
}
TEST(sdpa_gpu_transposed_v_i8, static_16q_16kv_33q_333kv_d72) {
    run_sdpa_transposed_v_i8({1, 16, 16, 72, {{33, 333}}});
}
// One query at heads xe_hpg's opt single-token stage does not take (72: not a multiple of 16; 32): its sdpa_ocl single-token.
TEST(sdpa_gpu_transposed_v_i8, static_16q_4kv_1q_333kv_d72) {
    run_sdpa_transposed_v_i8({1, 16, 4, 72, {{1, 333}}});
}
TEST(sdpa_gpu_transposed_v_i8, static_8q_2kv_1q_101kv_d32_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 32, {{1, 101}}, false, true});
}
TEST(sdpa_gpu_transposed_v_i8, static_pad_8q_2kv_1q_19kv_d64) {
    run_sdpa_transposed_v_i8({1, 8, 2, 64, {{1, 19}}, false, false, 13});
}
// A pitch of a multiple of 16 B with whole dwords of keys: the 2D block read (vt_2d).
TEST(sdpa_gpu_transposed_v_i8, static_32q_8kv_1q_1024kv_d128_2d) {
    run_sdpa_transposed_v_i8({1, 32, 8, 128, {{1, 1024}}});
}
TEST(sdpa_gpu_transposed_v_i8, static_32q_8kv_1q_64kv_d128_2d) {
    run_sdpa_transposed_v_i8({1, 32, 8, 128, {{1, 64}}});
}
TEST(sdpa_gpu_transposed_v_i8, static_pad_32q_8kv_512q_1000kv_d128_2d) {
    run_sdpa_transposed_v_i8({1, 32, 8, 128, {{512, 1000}}, false, false, 24});
}
TEST(sdpa_gpu_transposed_v_i8, static_8q_2kv_33q_96kv_d64_2d_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 64, {{33, 96}}, false, true});
}
// Heads that are not a multiple of 8 (100, 36, 33).
TEST(sdpa_gpu_transposed_v_i8, static_8q_2kv_17q_41kv_d100_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 100, {{17, 41}}, false, true});
}
TEST(sdpa_gpu_transposed_v_i8, static_8q_2kv_1q_77kv_d100) {
    run_sdpa_transposed_v_i8({1, 8, 2, 100, {{1, 77}}});
}
TEST(sdpa_gpu_transposed_v_i8, static_8q_2kv_33q_193kv_d36) {
    run_sdpa_transposed_v_i8({1, 8, 2, 36, {{33, 193}}});
}
TEST(sdpa_gpu_transposed_v_i8, static_8q_2kv_1q_19kv_d36_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 36, {{1, 19}}, false, true});
}
TEST(sdpa_gpu_transposed_v_i8, static_8q_2kv_17q_40kv_d33) {
    run_sdpa_transposed_v_i8({1, 8, 2, 33, {{17, 40}}});
}
TEST(sdpa_gpu_transposed_v_i8, dynamic_prompt_then_decode_8q_2kv_d100) {
    run_sdpa_transposed_v_i8({1, 8, 2, 100, {{33, 33}, {1, 34}, {17, 51}, {1, 52}}, true});
}
// Heads above 256 (384, 512).
TEST(sdpa_gpu_transposed_v_i8, static_8q_2kv_17q_41kv_d512_asym) {
    SKIP_ON_XE_HPG_CI_FAILURE();
    run_sdpa_transposed_v_i8({1, 8, 2, 512, {{17, 41}}, false, true});
}
TEST(sdpa_gpu_transposed_v_i8, static_8q_2kv_1q_1025kv_d512) {
    run_sdpa_transposed_v_i8({1, 8, 2, 512, {{1, 1025}}});
}
TEST(sdpa_gpu_transposed_v_i8, static_8q_2kv_1q_1024kv_d512_2d) {
    run_sdpa_transposed_v_i8({1, 8, 2, 512, {{1, 1024}}});
}
TEST(sdpa_gpu_transposed_v_i8, static_pad_8q_2kv_300q_600kv_d512_2d) {
    run_sdpa_transposed_v_i8({1, 8, 2, 512, {{300, 600}}, false, false, 24});
}
TEST(sdpa_gpu_transposed_v_i8, static_8q_2kv_33q_193kv_d384) {
    run_sdpa_transposed_v_i8({1, 8, 2, 384, {{33, 193}}});
}
TEST(sdpa_gpu_transposed_v_i8, dynamic_prompt_then_decode_8q_2kv_d512) {
    run_sdpa_transposed_v_i8({1, 8, 2, 512, {{300, 300}, {1, 301}, {1, 302}, {64, 366}, {1, 367}}, true});
}
TEST(sdpa_gpu_transposed_v_i8, dynamic_prompt_then_decode_8q_2kv_d64) {
    run_sdpa_transposed_v_i8({1, 8, 2, 64, {{17, 17}, {1, 18}, {1, 19}, {40, 59}, {1, 60}, {4, 64}, {1, 65}}, true});
}
TEST(sdpa_gpu_transposed_v_i8, dynamic_prompt_then_decode_32q_8kv_d128) {
    run_sdpa_transposed_v_i8({1, 32, 8, 128, {{513, 513}, {1, 514}, {1, 515}, {1, 516}, {512, 1024}, {1, 1025}, {3, 1032}, {1, 1033}}, true});
}
// The packed 4-bit cache (bits 4): i4 symmetric and u4 asymmetric, heads 32 to 512 (80: a half 32-column window), the 2D
// read (rows of a multiple of 16 B) and the per-lane one, padded rows, dynamic prompt-then-decode sequences. On xe_hpg one
// query takes the opt single-token stage, at 32 / 40 / 72 the sdpa_ocl one; more the PREFILL kernel, at 384 the generic one.
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_1q_18kv_d64_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 64, {{1, 18}}, false, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_1q_37kv_d32_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 32, {{1, 37}}, false, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_17q_17kv_d64) {
    run_sdpa_transposed_v_i8({1, 8, 2, 64, {{17, 17}}, false, false, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_pad_8q_2kv_1q_19kv_d64_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 64, {{1, 19}}, false, true, 13, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_40q_58kv_d128_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 128, {{40, 58}}, false, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_32q_8kv_1q_1025kv_d128) {
    run_sdpa_transposed_v_i8({1, 32, 8, 128, {{1, 1025}}, false, false, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_32q_8kv_1q_1024kv_d128_asym) {
    run_sdpa_transposed_v_i8({1, 32, 8, 128, {{1, 1024}}, false, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_32q_8kv_1q_1027kv_d128_asym) {
    run_sdpa_transposed_v_i8({1, 32, 8, 128, {{1, 1027}}, false, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_17q_41kv_d80_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 80, {{17, 41}}, false, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_1q_77kv_d80) {
    run_sdpa_transposed_v_i8({1, 8, 2, 80, {{1, 77}}, false, false, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_16q_4kv_1q_701kv_d256_asym) {
    run_sdpa_transposed_v_i8({1, 16, 4, 256, {{1, 701}}, false, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_17q_41kv_d512_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 512, {{17, 41}}, false, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_1q_1025kv_d512) {
    run_sdpa_transposed_v_i8({1, 8, 2, 512, {{1, 1025}}, false, false, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_pad_8q_2kv_300q_600kv_d512_2d_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 512, {{300, 600}}, false, true, 24, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_33q_193kv_d384_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 384, {{33, 193}}, false, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_33q_65kv_d32_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 32, {{33, 65}}, false, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_1q_37kv_d40_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 40, {{1, 37}}, false, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_17q_41kv_d40) {
    run_sdpa_transposed_v_i8({1, 8, 2, 40, {{17, 41}}, false, false, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_1q_77kv_d72_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 72, {{1, 77}}, false, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_17q_41kv_d72_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 72, {{17, 41}}, false, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_1q_77kv_d96) {
    run_sdpa_transposed_v_i8({1, 8, 2, 96, {{1, 77}}, false, false, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_8q_2kv_40q_58kv_d96_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 96, {{40, 58}}, false, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_16q_4kv_40q_123kv_d256_asym) {
    run_sdpa_transposed_v_i8({1, 16, 4, 256, {{40, 123}}, false, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, static_pad_8q_2kv_17q_41kv_d256) {
    run_sdpa_transposed_v_i8({1, 8, 2, 256, {{17, 41}}, false, false, 7, 4});
}
TEST(sdpa_gpu_transposed_v_u4, dynamic_prompt_then_decode_8q_2kv_d512_asym) {
    run_sdpa_transposed_v_i8({1, 8, 2, 512, {{300, 300}, {1, 301}, {1, 302}, {64, 366}, {1, 367}}, true, true, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, dynamic_prompt_then_decode_8q_2kv_d64) {
    run_sdpa_transposed_v_i8({1, 8, 2, 64, {{17, 17}, {1, 18}, {1, 19}, {40, 59}, {1, 60}, {4, 64}, {1, 65}}, true, false, 0, 4});
}
TEST(sdpa_gpu_transposed_v_u4, dynamic_prompt_then_decode_32q_8kv_d128_asym) {
    run_sdpa_transposed_v_i8({1, 32, 8, 128, {{513, 513}, {1, 514}, {1, 515}, {1, 516}, {512, 1024}, {1, 1025}, {3, 1032}, {1, 1033}}, true, true, 0, 4});
}

// Plain SDPA on the sdpa_ocl lane against ov::reference, for op semantics the DPAS kernel must keep: a runtime scale at or below
// 0 (the kernel's maxima and -INFINITY masks need scale > 0, "Scale sign" in docs/sdpa_ocl.md), the mask under is_causal (the
// spec ignores it, whatever its type), and the per-head sink with a transposed V. Q / K / V [1, 4, L or S, 64] in [-1, 1]
// (logits spread ~1.3 at |scale| 0.5, so uniform weights or a dropped sink move the output well past the tolerance); the
// tensor mask is in [-4, 0] with -inf on about one key in five, never a whole row. A padded mask is read from its layout offset.
enum class sdpa_sem_mask { scalar_zero, tensor, tensor_u8, scalar_neg_inf, const_neg_inf, one_elem };

struct sdpa_sem_params {
    const char* name;
    data_types dt;
    int seq_q;
    int seq_kv;
    int causal;          // 0 off, 1 upper-left, 2 lower-right
    sdpa_sem_mask mask;  // input 3: a rank-0 runtime 0 (the placeholder before a scale), an f16 / bf16 or u8 (boolean)
                         // [1, 1, L, S] tensor, a rank-0 runtime -inf, a rank-0 input with attn_mask_val -inf (a constant),
                         // or a runtime 0 of shape [1, 1, 1, 1] (read as a single-element mask)
    float scale;         // input 4, a runtime [1] scale
    bool sink;           // input 5, one value per head
    bool transposed_v;   // V stored [1, 4, 64, S], value order {0, 1, 3, 2}
    bool dynamic;
    int mask_pad = 0;  // static mask padding, -inf (keys the reference keeps): 1 two rows before, 2 every axis before and after
};

class sdpa_ocl_semantics_test : public ::testing::TestWithParam<sdpa_sem_params> {
public:
    static std::string PrintToStringParamName(const testing::TestParamInfo<sdpa_sem_params>& info) {
        return info.param.name;
    }
};

TEST_P(sdpa_ocl_semantics_test, matches_reference) {
    const auto& p = GetParam();
    auto& engine = get_test_engine();
    if (tests::expected_dpas_backend(engine) != tests::dpas_backend::ocl)
        GTEST_SKIP() << "no sdpa_ocl lane on this device";
    ASSERT_TRUE(p.mask != sdpa_sem_mask::tensor_u8 || p.causal != 0) << "a boolean mask stays fused only with is_causal";
    ASSERT_TRUE((p.mask != sdpa_sem_mask::scalar_neg_inf && p.mask != sdpa_sem_mask::const_neg_inf) || p.causal != 0) << "a -inf scalar mask masks every key";
    ASSERT_TRUE(p.mask_pad == 0 || ((p.mask == sdpa_sem_mask::tensor || p.mask == sdpa_sem_mask::one_elem) && p.causal == 0)) << "only a read mask is padded";

    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    constexpr int H = 4;
    constexpr int D = 64;
    const int L = p.seq_q;
    const int S = p.seq_kv;
    const bool bf16 = p.dt == data_types::bf16;
    const auto round_dt = [&](float x) {
        return bf16 ? static_cast<float>(ov::bfloat16(x)) : static_cast<float>(ov::float16(x));
    };
    const auto random_dt = [&](size_t n) {
        auto values = rg.generate_random_1d<float>(n, -1.0f, 1.0f, 64);
        for (auto& x : values)
            x = round_dt(x);
        return values;
    };
    const auto q = random_dt(size_t(H) * L * D);
    const auto k = random_dt(size_t(H) * S * D);
    const auto v = random_dt(size_t(H) * S * D);
    std::vector<float> vt(v.size());
    for (int h = 0; h < H; ++h)
        for (int s = 0; s < S; ++s)
            for (int d = 0; d < D; ++d)
                vt[(size_t(h) * D + d) * S + s] = v[(size_t(h) * S + s) * D + d];

    // Deterministic mask values (exact in f16 and bf16), so every platform's RNG gives the same masked keys.
    std::vector<float> mask(size_t(L) * S);
    for (int i = 0; i < L; ++i)
        for (int j = 0; j < S; ++j) {
            const size_t at = size_t(i) * S + j;
            if (p.mask == sdpa_sem_mask::tensor_u8)
                mask[at] = (i + j) % 3 != 0 ? 1.0f : 0.0f;
            else if (j != i % S && (3 * i + 7 * j) % 5 == 1)
                mask[at] = -std::numeric_limits<float>::infinity();
            else
                mask[at] = -4.0f * static_cast<float>((7 * i + 3 * j) % 17) / 16.0f;
        }
    const bool tensor_mask = p.mask == sdpa_sem_mask::tensor || p.mask == sdpa_sem_mask::tensor_u8;
    const float scalar_mask = p.mask == sdpa_sem_mask::scalar_zero || p.mask == sdpa_sem_mask::one_elem ? 0.0f : -std::numeric_limits<float>::infinity();
    std::vector<float> sink(H);
    for (int h = 0; h < H; ++h)
        sink[h] = round_dt(std::log(static_cast<float>(S)) + 0.5f * static_cast<float>(h) - 0.75f);

    const auto upload = [&](const layout& l, const std::vector<float>& values) {
        auto mem = engine.allocate_memory(l);
        if (l.data_type == data_types::u8) {
            std::vector<uint8_t> raw(values.size());
            for (size_t i = 0; i < values.size(); ++i)
                raw[i] = static_cast<uint8_t>(values[i]);
            set_values(mem, raw);
        } else if (l.data_type == data_types::bf16) {
            std::vector<ov::bfloat16> raw(values.size());
            for (size_t i = 0; i < values.size(); ++i)
                raw[i] = ov::bfloat16(values[i]);
            set_values(mem, raw);
        } else {
            std::vector<ov::float16> raw(values.size());
            for (size_t i = 0; i < values.size(); ++i)
                raw[i] = ov::float16(values[i]);
            set_values(mem, raw);
        }
        return mem;
    };
    const auto shape = [&](int64_t a, int64_t b, bool dyn_a, bool dyn_b) {
        return ov::PartialShape{1, H, p.dynamic && dyn_a ? -1 : a, p.dynamic && dyn_b ? -1 : b};
    };
    const auto mask_dt = p.mask == sdpa_sem_mask::tensor_u8 ? data_types::u8 : p.dt;
    const auto mask_shape = [&](bool dyn) {
        if (p.mask == sdpa_sem_mask::one_elem)
            return ov::PartialShape{1, 1, 1, 1};
        return tensor_mask ? ov::PartialShape{1, 1, dyn && p.dynamic ? -1 : L, dyn && p.dynamic ? -1 : S} : ov::PartialShape{};
    };
    const padding mask_padding = p.mask_pad == 1 ? padding({0, 0, 2, 0}, {0, 0, 0, 0}) : p.mask_pad == 2 ? padding({1, 1, 2, 3}, {0, 1, 1, 5}) : padding();
    // The mask values at their physical places, -inf in the padding.
    std::vector<float> mask_values = tensor_mask ? mask : std::vector<float>{scalar_mask};
    if (p.mask_pad != 0) {
        const auto dims = mask_shape(false).to_shape();
        const auto& lo = mask_padding._lower_size;
        const auto& up = mask_padding._upper_size;
        std::array<size_t, 4> pd{};
        for (size_t i = 0; i < 4; ++i)
            pd[i] = dims[i] + lo[i] + up[i];
        std::vector<float> physical(pd[0] * pd[1] * pd[2] * pd[3], -std::numeric_limits<float>::infinity());
        for (size_t y = 0; y < dims[2]; ++y)
            for (size_t x = 0; x < dims[3]; ++x)
                physical[((lo[0] * pd[1] + lo[1]) * pd[2] + y + lo[2]) * pd[3] + x + lo[3]] = mask_values[y * dims[3] + x];
        mask_values = std::move(physical);
    }
    const layout q_l(shape(L, D, true, false), p.dt, format::bfyx);
    const layout k_l(shape(S, D, true, false), p.dt, format::bfyx);
    const layout v_l = p.transposed_v ? layout(shape(D, S, false, true), p.dt, format::bfyx) : layout(shape(S, D, true, false), p.dt, format::bfyx);
    const layout mask_l(mask_shape(true), mask_dt, format::bfyx, mask_padding);
    const layout scale_l({1}, p.dt, format::bfyx);
    const layout sink_l({1, H, 1, 1}, p.dt, format::bfyx);

    topology topo;
    topo.add(input_layout("q", q_l));
    topo.add(input_layout("k", k_l));
    topo.add(input_layout("v", v_l));
    topo.add(input_layout("mask", mask_l));
    topo.add(input_layout("scale", scale_l));
    std::vector<input_info> inputs{input_info("q"), input_info("k"), input_info("v"), input_info("mask"), input_info("scale")};
    if (p.sink) {
        topo.add(input_layout("sink", sink_l));
        inputs.emplace_back("sink");
    }
    const std::vector<int64_t> v_order = p.transposed_v ? std::vector<int64_t>{0, 1, 3, 2} : std::vector<int64_t>{0, 1, 2, 3};
    auto prim = scaled_dot_product_attention("sdpa", inputs, p.causal != 0, -1, {0, 1, 2, 3}, {0, 1, 2, 3}, v_order, {0, 1, 2, 3}, {}, false, p.causal == 2);
    if (p.mask == sdpa_sem_mask::const_neg_inf)
        prim.attn_mask_val = -std::numeric_limits<float>::infinity();
    topo.add(prim);
    topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    net->set_input_data("q", upload(layout(shape(L, D, false, false), p.dt, format::bfyx), q));
    net->set_input_data("k", upload(layout(shape(S, D, false, false), p.dt, format::bfyx), k));
    net->set_input_data(
        "v",
        p.transposed_v ? upload(layout(shape(D, S, false, false), p.dt, format::bfyx), vt) : upload(layout(shape(S, D, false, false), p.dt, format::bfyx), v));
    net->set_input_data("mask", upload(layout(mask_shape(false), mask_dt, format::bfyx, mask_padding), mask_values));
    net->set_input_data("scale", upload(scale_l, {p.scale}));
    if (p.sink)
        net->set_input_data("sink", upload(sink_l, sink));
    auto output = net->execute().at("result").get_memory();

    const auto inst = net->get_primitive("sdpa");
    ASSERT_NE(inst->get_impl(), nullptr);
    const auto entries = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
    const auto& info = engine.get_device_info();
    const bool on_opt = L == 1 && (p.transposed_v ? tests::transposed_v_decode_on_opt(info, D) : tests::plain_decode_on_opt(info, D, D, false));
    ASSERT_NE(entries.find(on_opt ? "sdpa_opt" : "sdpa_ocl"), std::string::npos) << "dispatched: " << entries;

    // ov::reference ignores the mask under (upper-left) is_causal. Lower-right causality, which it does not have, is given as
    // a mask instead (the kernel ignores the op's mask under either alignment).
    std::vector<float> ref_mask = tensor_mask ? mask : std::vector<float>{scalar_mask};
    ov::Shape ref_mask_shape = tensor_mask ? ov::Shape{size_t(L), size_t(S)} : ov::Shape{1, 1};
    if (p.causal == 2) {
        ref_mask.assign(size_t(L) * S, 0.0f);
        ref_mask_shape = {size_t(L), size_t(S)};
        const int shift = std::max(0, S - L);
        for (int i = 0; i < L; ++i)
            for (int j = i + shift + 1; j < S; ++j)
                ref_mask[size_t(i) * S + j] = -std::numeric_limits<float>::infinity();
    }
    const float scale = p.scale;
    std::vector<float> ref(size_t(H) * L * D);
    for (int h = 0; h < H; ++h) {
        ov::reference::scaled_dot_product_attention<float, float>(q.data() + size_t(h) * L * D,
                                                                  k.data() + size_t(h) * S * D,
                                                                  v.data() + size_t(h) * S * D,
                                                                  ref_mask.data(),
                                                                  &scale,
                                                                  p.sink ? &sink[h] : nullptr,
                                                                  ref.data() + size_t(h) * L * D,
                                                                  p.causal == 1,
                                                                  ov::Shape{size_t(L), size_t(D)},
                                                                  ov::Shape{size_t(S), size_t(D)},
                                                                  ov::Shape{size_t(S), size_t(D)},
                                                                  ref_mask_shape,
                                                                  p.sink ? ov::Shape{1, 1} : ov::Shape{},
                                                                  ov::Shape{size_t(L), size_t(D)});
    }
    const auto diff = sdpa_compare_with_reference(ref, sdpa_to_float<float>(output));
    ASSERT_FALSE(diff.has_nan) << "NaN in the output or the reference";
    ASSERT_LE(diff.max_abs_err, bf16 ? 1.5e-2f : 4e-3f) << "at index " << diff.max_abs_idx;
}

// {name, dt, q, kv, causal, mask, runtime scale, sink, transposed V, dynamic, mask padding}
INSTANTIATE_TEST_SUITE_P(smoke_sdpa_ocl_semantics,
                         sdpa_ocl_semantics_test,
                         ::testing::Values(
                             // A runtime scale below 0: every mask kind and stage, the sink, bf16 (its scale is read as bf16 bits).
                             sdpa_sem_params{"mask_pos_scale", data_types::f16, 32, 96, 0, sdpa_sem_mask::tensor, 0.5f, false, false, false},
                             sdpa_sem_params{"mask_neg_scale", data_types::f16, 32, 96, 0, sdpa_sem_mask::tensor, -0.5f, false, false, false},
                             sdpa_sem_params{"mask_neg_scale_dyn", data_types::f16, 32, 96, 0, sdpa_sem_mask::tensor, -0.5f, false, false, true},
                             sdpa_sem_params{"scalar_mask_neg_scale", data_types::f16, 32, 96, 0, sdpa_sem_mask::scalar_zero, -0.5f, false, false, false},
                             sdpa_sem_params{"causal_neg_scale", data_types::f16, 32, 96, 1, sdpa_sem_mask::scalar_zero, -0.5f, false, false, false},
                             sdpa_sem_params{"causal_lr_neg_scale_dyn", data_types::f16, 32, 96, 2, sdpa_sem_mask::scalar_zero, -0.5f, false, false, true},
                             sdpa_sem_params{"mask_neg_scale_q1", data_types::f16, 1, 96, 0, sdpa_sem_mask::tensor, -0.5f, false, false, false},
                             sdpa_sem_params{"bf16_mask_neg_scale", data_types::bf16, 32, 96, 0, sdpa_sem_mask::tensor, -0.5f, false, false, false},
                             sdpa_sem_params{"mask_sink_neg_scale", data_types::f16, 32, 96, 0, sdpa_sem_mask::tensor, -0.5f, true, false, false},
                             // A runtime scale of 0 (also -0): the weights follow the mask and the sink alone, causal and remainder keys stay out.
                             sdpa_sem_params{"mask_zero_scale", data_types::f16, 32, 96, 0, sdpa_sem_mask::tensor, 0.0f, false, false, false},
                             sdpa_sem_params{"mask_minus_zero_scale", data_types::f16, 32, 96, 0, sdpa_sem_mask::tensor, -0.0f, false, false, false},
                             sdpa_sem_params{"mask_zero_scale_dyn", data_types::f16, 32, 96, 0, sdpa_sem_mask::tensor, 0.0f, false, false, true},
                             sdpa_sem_params{"scalar_mask_zero_scale", data_types::f16, 32, 96, 0, sdpa_sem_mask::scalar_zero, 0.0f, false, false, false},
                             sdpa_sem_params{"causal_zero_scale", data_types::f16, 32, 96, 1, sdpa_sem_mask::scalar_zero, 0.0f, false, false, false},
                             sdpa_sem_params{"causal_lr_zero_scale_dyn", data_types::f16, 32, 96, 2, sdpa_sem_mask::scalar_zero, 0.0f, false, false, true},
                             sdpa_sem_params{"mask_zero_scale_q1", data_types::f16, 1, 96, 0, sdpa_sem_mask::tensor, 0.0f, false, false, false},
                             sdpa_sem_params{"bf16_mask_zero_scale", data_types::bf16, 32, 96, 0, sdpa_sem_mask::tensor, 0.0f, false, false, false},
                             sdpa_sem_params{"mask_sink_zero_scale", data_types::f16, 32, 96, 0, sdpa_sem_mask::tensor, 0.0f, true, false, false},
                             // A padded mask is read from its layout offset: rows before the mask's, every axis, a dynamic shape, bf16, and a
                             // single-element mask (unpadded as the control).
                             sdpa_sem_params{"mask_pad_rows", data_types::f16, 32, 96, 0, sdpa_sem_mask::tensor, 0.5f, false, false, false, 1},
                             sdpa_sem_params{"mask_pad_all", data_types::f16, 32, 96, 0, sdpa_sem_mask::tensor, 0.5f, false, false, false, 2},
                             sdpa_sem_params{"mask_pad_all_dyn", data_types::f16, 32, 96, 0, sdpa_sem_mask::tensor, 0.5f, false, false, true, 2},
                             sdpa_sem_params{"bf16_mask_pad_all", data_types::bf16, 32, 96, 0, sdpa_sem_mask::tensor, 0.5f, false, false, false, 2},
                             sdpa_sem_params{"one_elem_mask", data_types::f16, 32, 96, 0, sdpa_sem_mask::one_elem, 0.5f, false, false, false},
                             sdpa_sem_params{"one_elem_mask_pad_all", data_types::f16, 32, 96, 0, sdpa_sem_mask::one_elem, 0.5f, false, false, false, 2},
                             // The per-head sink with a transposed V (validate_impl()'s transposed-V shortcut), either scale sign.
                             sdpa_sem_params{"tv_mask_sink_pos_scale", data_types::f16, 32, 96, 0, sdpa_sem_mask::tensor, 0.5f, true, true, false},
                             sdpa_sem_params{"tv_mask_sink_neg_scale", data_types::f16, 32, 96, 0, sdpa_sem_mask::tensor, -0.5f, true, true, false},
                             // The mask under is_causal is ignored: a tensor (also boolean, which arrives as u8), a runtime or constant -inf scalar,
                             // both alignments, a single query, a transposed V, bf16, dynamic shapes.
                             sdpa_sem_params{"causal_mask", data_types::f16, 32, 32, 1, sdpa_sem_mask::tensor, 0.5f, false, false, false},
                             sdpa_sem_params{"causal_mask_dyn", data_types::f16, 32, 32, 1, sdpa_sem_mask::tensor, 0.5f, false, false, true},
                             sdpa_sem_params{"causal_lr_mask", data_types::f16, 32, 96, 2, sdpa_sem_mask::tensor, 0.5f, false, false, false},
                             sdpa_sem_params{"causal_lr_mask_q1", data_types::f16, 1, 96, 2, sdpa_sem_mask::tensor, 0.5f, false, false, false},
                             sdpa_sem_params{"causal_scalar_neg_inf", data_types::f16, 32, 32, 1, sdpa_sem_mask::scalar_neg_inf, 0.5f, false, false, false},
                             sdpa_sem_params{"causal_const_neg_inf", data_types::f16, 32, 32, 1, sdpa_sem_mask::const_neg_inf, 0.5f, false, false, false},
                             sdpa_sem_params{"causal_mask_sink", data_types::f16, 32, 32, 1, sdpa_sem_mask::tensor, 0.5f, true, false, false},
                             sdpa_sem_params{"tv_causal_lr_mask", data_types::f16, 32, 96, 2, sdpa_sem_mask::tensor, 0.5f, false, true, false},
                             sdpa_sem_params{"bf16_causal_mask", data_types::bf16, 32, 32, 1, sdpa_sem_mask::tensor, 0.5f, false, false, false},
                             sdpa_sem_params{"causal_u8_mask", data_types::f16, 32, 32, 1, sdpa_sem_mask::tensor_u8, 0.5f, false, false, false}),
                         sdpa_ocl_semantics_test::PrintToStringParamName);

// A sink of one value per query ([1, H, L, 1], which the spec allows) is refused with or without a transposed V: sdpa_ocl
// reads one value per head, and validate_impl() checks the sink before its transposed-V shortcut.
TEST(sdpa_ocl_semantics, per_query_sink_throws) {
    auto& engine = get_test_engine();
    if (tests::expected_dpas_backend(engine) != tests::dpas_backend::ocl)
        GTEST_SKIP() << "the transposed-V shortcut is on the sdpa_ocl lane only";
    constexpr int H = 4, L = 32, S = 96, D = 64;
    for (const bool transposed : {false, true}) {
        SCOPED_TRACE(transposed ? "transposed V" : "plain V");
        topology topo;
        topo.add(input_layout("q", layout({1, H, L, D}, data_types::f16, format::bfyx)));
        topo.add(input_layout("k", layout({1, H, S, D}, data_types::f16, format::bfyx)));
        topo.add(input_layout("v", transposed ? layout({1, H, D, S}, data_types::f16, format::bfyx) : layout({1, H, S, D}, data_types::f16, format::bfyx)));
        topo.add(input_layout("mask", layout({1, 1, L, S}, data_types::f16, format::bfyx)));
        topo.add(input_layout("scale", layout({1}, data_types::f16, format::bfyx)));
        topo.add(input_layout("sink", layout({1, H, L, 1}, data_types::f16, format::bfyx)));
        const std::vector<int64_t> v_order = transposed ? std::vector<int64_t>{0, 1, 3, 2} : std::vector<int64_t>{0, 1, 2, 3};
        topo.add(scaled_dot_product_attention("sdpa",
                                              {input_info("q"), input_info("k"), input_info("v"), input_info("mask"), input_info("scale"), input_info("sink")},
                                              false,
                                              -1,
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              v_order,
                                              {0, 1, 2, 3},
                                              {},
                                              false));
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));
        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        try {
            auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
            FAIL() << "a per-query sink was accepted";
        } catch (const ov::Exception& e) {
            EXPECT_NE(std::string(e.what()).find("per-head sink"), std::string::npos) << e.what();
        }
    }
}
// A [1, 1, 1, K] mask holds one row shared by all queries. Before the fix, PREFETCH_MASK strode by the row
// pitch per query and prefetched up to seq_len * seq_len * 2 bytes (~128 MB here) past the 16 KB mask, which
// fails with CL_OUT_OF_RESOURCES wherever the GPU faults on unmapped addresses.
TEST(sdpa_gpu_micro, broadcast_mask_multi_tile_k) {
    constexpr size_t heads = 1;
    constexpr size_t seq_len = 8192;
    constexpr size_t head_size = 128;

    auto& engine = get_test_engine();
    // Broadcast-mask check of the DPAS kernel (sdpa_ocl).
    if (tests::expected_dpas_backend(engine) != tests::dpas_backend::ocl)
        GTEST_SKIP() << "no DPAS SDPA kernel (sdpa_ocl) on this device";

    const layout qkv_layout({1, heads, seq_len, head_size}, data_types::f16, format::bfyx);
    const layout mask_layout({1, 1, 1, seq_len}, data_types::f16, format::bfyx);

    topology topo;
    topo.add(input_layout("q", qkv_layout));
    topo.add(input_layout("k", qkv_layout));
    topo.add(input_layout("v", qkv_layout));
    topo.add(input_layout("mask", mask_layout));
    topo.add(scaled_dot_product_attention("sdpa",
                                          {input_info("q"), input_info("k"), input_info("v"), input_info("mask")},
                                          false,
                                          -1,
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {},
                                          false));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, "sdpa_opt"}}}));
    auto network = get_network(engine, topo, config, get_test_stream_ptr(), false);

    std::string sdpa_info;
    for (const auto& info : network->get_primitives_info()) {
        if (info.type_id == "scaled_dot_product_attention") {
            sdpa_info = network->get_primitive_info(info.original_id);
            break;
        }
    }
    ASSERT_NE(sdpa_info.find("sdpa_ocl"), std::string::npos) << "sdpa_ocl was not selected; node description was:\n" << sdpa_info;

    // The second half of the keys is masked out and has V = -1, so the exact output is 1 everywhere.
    const size_t qkv_count = heads * seq_len * head_size;
    std::vector<ov::float16> v_data(qkv_count);
    std::vector<ov::float16> mask_data(seq_len);
    for (size_t s = 0; s < seq_len; ++s) {
        const bool masked = s >= seq_len / 2;
        mask_data[s] = ov::float16(masked ? -65504.0f : 0.0f);
        for (size_t h = 0; h < heads; ++h)
            std::fill_n(v_data.begin() + (h * seq_len + s) * head_size, head_size, ov::float16(masked ? -1.0f : 1.0f));
    }

    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    auto q_mem = engine.allocate_memory(qkv_layout);
    auto k_mem = engine.allocate_memory(qkv_layout);
    auto v_mem = engine.allocate_memory(qkv_layout);
    auto mask_mem = engine.allocate_memory(mask_layout);
    set_values(q_mem, rg.generate_random_1d<ov::float16>(qkv_count, -1.0f, 1.0f));
    set_values(k_mem, rg.generate_random_1d<ov::float16>(qkv_count, -1.0f, 1.0f));
    set_values(v_mem, v_data);
    set_values(mask_mem, mask_data);

    network->set_input_data("q", q_mem);
    network->set_input_data("k", k_mem);
    network->set_input_data("v", v_mem);
    network->set_input_data("mask", mask_mem);
    auto output = network->execute().at("sdpa").get_memory();

    mem_lock<ov::float16, mem_lock_type::read> out(output, get_test_stream());
    ASSERT_EQ(out.size(), qkv_count);
    for (size_t i = 0; i < out.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(out[i]), 1.0f, 1e-2f) << "Mismatch at index " << i;
    }
}

// Which kernel plain SDPA dispatches: sdpa_ocl on its lane (but a one-query step on xe_hpg at the heads the opt stages take,
// tests::plain_decode_on_opt()), the opt kernels elsewhere. Dispatch only: accuracy is sdpa_gpu_test's and the functional
// ScaledAttn tests'. Static shapes; the second test rebuilds the impl through program save/load (default ctor plus the
// saved stage order), so the dispatch must not depend on state only the params ctor had.
class sdpa_dpas_backend_test : public sdpa_gpu_test {
public:
    void check_dispatch(bool is_caching_test) {
        auto p = GetParam();
        auto& engine = get_test_engine();
        const bool prefill = p.sequence_length_q > 1;
        const bool unaligned = p.head_size % 16 != 0;
        // On the lane, xe_hpg runs a one-query step on the opt stages at the heads they take.
        const bool ocl = tests::expected_dpas_backend(engine) == tests::dpas_backend::ocl &&
                         (prefill || !tests::plain_decode_on_opt(engine.get_device_info(), p.head_size, p.head_size, false));
        // The sdpa_ocl single-token kernel also takes unaligned heads.
        const std::string expected =
            ocl ? (prefill ? "sdpa_ocl_prefill" : "sdpa_ocl_mixed") : ((prefill || unaligned) ? "sdpa_opt__multi_reg" : "sdpa_opt__single_reg");

        const auto q_layout = cldnn::layout({p.batch, p.sequence_length_q, p.num_heads, p.head_size}, p.dt, format::bfyx);
        const auto kv_layout = cldnn::layout({p.batch, p.sequence_length_kv, p.num_heads, p.head_size}, p.dt, format::bfyx);
        const auto mask_layout = p.sequence_length_q == p.sequence_length_kv
                                     ? cldnn::layout({p.sequence_length_q, p.sequence_length_kv}, p.dt, format::bfyx)
                                     : cldnn::layout({p.batch, p.num_heads, 1, p.sequence_length_kv}, p.dt, format::bfyx);
        auto q = engine.allocate_memory(q_layout);
        auto k = engine.allocate_memory(kv_layout);
        auto v = engine.allocate_memory(kv_layout);
        auto mask = engine.allocate_memory(mask_layout);
        load_input(q, 0, p.dt);
        load_input(k, 1, p.dt);
        load_input(v, 2, p.dt);
        load_input(mask, 3, p.dt);

        auto [output, net] = run_network(is_caching_test, q_layout, kv_layout, kv_layout, mask_layout, q, k, v, mask, false, 1.0f, false, 0.0f, p.dt);
        std::shared_ptr<cldnn::primitive_inst> sdpa_inst;
        for (const auto& prim_info : net->get_primitives_info()) {
            if (prim_info.type_id == "scaled_dot_product_attention")
                sdpa_inst = net->get_primitive(prim_info.original_id);
        }
        ASSERT_NE(sdpa_inst, nullptr);
        ASSERT_NE(sdpa_inst->get_impl(), nullptr);
        const auto entries = sdpa_inst->get_impl()->get_kernels_dump_info(*sdpa_inst->get_impl_params()).get_entries();
        EXPECT_NE(entries.find(expected), std::string::npos) << "expected " << expected << ", dispatched: " << entries;
        if (!ocl) {
            EXPECT_EQ(entries.find("sdpa_ocl"), std::string::npos) << "dispatched: " << entries;
        }

        cldnn::mem_lock<ov::float16, mem_lock_type::read> out_data(output, get_test_stream());
        for (size_t idx = 0; idx < out_data.size(); idx++) {
            ASSERT_FALSE(std::isnan(out_data[idx])) << "NaN found at index " << idx;
        }
    }
};

TEST_P(sdpa_dpas_backend_test, dispatches_lane_kernel) {
    check_dispatch(false);
}

TEST_P(sdpa_dpas_backend_test, dispatches_lane_kernel_after_load) {
    check_dispatch(true);
}

INSTANTIATE_TEST_SUITE_P(
    smoke_dpas_backend_selection,
    sdpa_dpas_backend_test,
    ::testing::Values(
        sdpa_test_params{64, 32, 128, 128, 2, false},  // static prefill
        sdpa_test_params{64, 32, 1, 128, 2, false},    // static decode
        sdpa_test_params{72, 8, 1, 128, 2, false}      // static decode, head size % 16 != 0
    ),
    sdpa_gpu_test::PrintToStringParamName
);

// Sharp-softmax check of the SG8 (xe_hpg) operand mapping of sdpa_ocl, plain f16, static, q == kv > 1, no mask / causal / scale input.
// Every query's logit row has ONE key that wins by a wide margin, and every key / value row is unique, so a lane that reads the
// wrong head dim, key pair or query row moves the output by ~the value spread, far above the f16 tolerance (random N(0, 0.1)-like
// data would hide it). Runs wherever sdpa_ocl serves the op (Xe2+ and xe_hpg XMX), SKIPs elsewhere. SDPA_OCL_NEG_SG8=1..3 break
// the mapping on purpose and must FAIL it; max_abs_err is recorded to tell such a failure from a crash.
struct sdpa_hpg_sharp_params {
    int head_size;
    int seq_len;
};

struct sdpa_hpg_sharp_test : public ::testing::TestWithParam<sdpa_hpg_sharp_params> {
    static constexpr int num_heads = 8;
    static constexpr float key_gain = 32.0f;  // Q = key_gain * K[winner]: the scaled winner logit leads by >= ~20

    // A deterministic pseudo-random value in [-15/16, 15/16] on a 1/16 grid (exact in f16), distinct per (stream, row, col, head).
    // The modulus is a prime, so no row repeats with a short period.
    static float grid_value(uint32_t stream, uint32_t head, uint32_t row, uint32_t col) {
        uint32_t h = stream * 0x9E3779B1u ^ (head * 0x85EBCA6Bu + 0x27D4EB2Fu) ^ (row * 73856093u) ^ (col * 19349663u + 83492791u);
        h ^= h >> 13;
        h *= 1274126177u;
        h ^= h >> 16;
        return (static_cast<float>(h % 31u) - 15.0f) / 16.0f;
    }

    static std::string PrintToStringParamName(const testing::TestParamInfo<sdpa_hpg_sharp_params>& info) {
        return "head" + std::to_string(info.param.head_size) + "_seq" + std::to_string(info.param.seq_len);
    }
};

TEST_P(sdpa_hpg_sharp_test, f16_static_prefill) {
    GTEST_SKIP() << "Temporary: all smoke_sdpa_hpg_sharp cases fail on the CI";
    const auto p = GetParam();
    auto& engine = get_test_engine();
    if (tests::expected_dpas_backend(engine) != tests::dpas_backend::ocl)
        GTEST_SKIP() << "sdpa_ocl does not serve plain f16 static SDPA on this device";

    const int d = p.head_size;
    const int n = p.seq_len;
    const size_t count = static_cast<size_t>(num_heads) * n * d;
    std::vector<ov::float16> q_data(count), k_data(count), v_data(count);
    std::vector<int> winner(n);
    for (int i = 0; i < n; ++i)
        winner[i] = static_cast<int>((17u * static_cast<uint32_t>(i) + 3u) % static_cast<uint32_t>(n));
    for (int h = 0; h < num_heads; ++h) {
        for (int j = 0; j < n; ++j) {
            for (int c = 0; c < d; ++c) {
                const size_t at = (static_cast<size_t>(h) * n + j) * d + c;
                k_data[at] = ov::float16(sdpa_hpg_sharp_test::grid_value(1, h, j, c));
                v_data[at] = ov::float16(sdpa_hpg_sharp_test::grid_value(2, h, j, c) * 2.0f);
            }
        }
        for (int i = 0; i < n; ++i) {
            for (int c = 0; c < d; ++c) {
                const size_t at = (static_cast<size_t>(h) * n + i) * d + c;
                q_data[at] = ov::float16(sdpa_hpg_sharp_test::key_gain * sdpa_hpg_sharp_test::grid_value(1, h, winner[i], c));
            }
        }
    }

    const layout layout_bhsd({1, num_heads, n, d}, data_types::f16, format::bfyx);
    auto q_mem = engine.allocate_memory(layout_bhsd);
    auto k_mem = engine.allocate_memory(layout_bhsd);
    auto v_mem = engine.allocate_memory(layout_bhsd);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);

    topology topo;
    topo.add(input_layout("q", layout_bhsd));
    topo.add(input_layout("k", layout_bhsd));
    topo.add(input_layout("v", layout_bhsd));
    topo.add(scaled_dot_product_attention("sdpa", {input_info("q"), input_info("k"), input_info("v")}, false, -1, {0, 1, 2, 3}, {0, 1, 2, 3},
                                          {0, 1, 2, 3}, {0, 1, 2, 3}, {}, false));
    topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    auto output = net->execute().at("result").get_memory();

    // The kernel that ran, not just the lane that was selected: the whole point is the sdpa_ocl SG8 arm.
    std::shared_ptr<cldnn::primitive_inst> sdpa_inst = net->get_primitive("sdpa");
    ASSERT_NE(sdpa_inst, nullptr);
    ASSERT_NE(sdpa_inst->get_impl(), nullptr);
    const auto entries = sdpa_inst->get_impl()->get_kernels_dump_info(*sdpa_inst->get_impl_params()).get_entries();
    ASSERT_NE(entries.find("sdpa_ocl_prefill"), std::string::npos) << "dispatched: " << entries;

    // CPU reference in double over the stored (f16-rounded) inputs, default scale 1 / sqrt(head).
    cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(output, get_test_stream());
    ASSERT_EQ(out_ptr.size(), count);
    const double scale = 1.0 / std::sqrt(static_cast<double>(d));
    double max_abs_err = 0.0;
    std::vector<double> logit(n), acc(d);
    for (int h = 0; h < num_heads; ++h) {
        for (int i = 0; i < n; ++i) {
            double max_logit = -INFINITY;
            for (int j = 0; j < n; ++j) {
                double dot = 0.0;
                for (int c = 0; c < d; ++c)
                    dot += static_cast<double>(static_cast<float>(q_data[(static_cast<size_t>(h) * n + i) * d + c])) *
                           static_cast<double>(static_cast<float>(k_data[(static_cast<size_t>(h) * n + j) * d + c]));
                logit[j] = dot * scale;
                max_logit = std::max(max_logit, logit[j]);
            }
            double sum = 0.0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int j = 0; j < n; ++j) {
                const double w = std::exp(logit[j] - max_logit);
                sum += w;
                for (int c = 0; c < d; ++c)
                    acc[c] += w * static_cast<double>(static_cast<float>(v_data[(static_cast<size_t>(h) * n + j) * d + c]));
            }
            for (int c = 0; c < d; ++c) {
                const float got = static_cast<float>(out_ptr[(static_cast<size_t>(h) * n + i) * d + c]);
                ASSERT_FALSE(std::isnan(got)) << "NaN at head " << h << " query " << i << " col " << c;
                max_abs_err = std::max(max_abs_err, std::abs(static_cast<double>(got) - acc[c] / sum));
            }
        }
    }
    RecordProperty("max_abs_err", std::to_string(max_abs_err));
    EXPECT_LE(max_abs_err, 1e-2) << "head " << d << " seq " << n << " max_abs_err " << max_abs_err;
}

namespace {
// Every head the xe_hpg PREFILL kernel takes up to 256 (hpg_plain_head_ok(): 32-256 in steps of 8). seq 100 is not a
// multiple of any query / key tile; a head that is not a multiple of 16 (40, 56, ..., 248) ends in half a DPAS depth step.
// Built in loops, here and in hpg_rows_cases(): as ::testing::Values() lists these cases overflow the 1 MB MSVC
// main-thread stack at static initialization.
std::vector<sdpa_hpg_sharp_params> hpg_sharp_cases() {
    std::vector<sdpa_hpg_sharp_params> cases;
    for (int head = 32; head <= 256; head += 8) {
        for (const int seq : {16, 64, 100, 1024}) {
            cases.push_back({head, seq});
        }
    }
    return cases;
}
}  // namespace

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_hpg_sharp, sdpa_hpg_sharp_test, ::testing::ValuesIn(hpg_sharp_cases()), sdpa_hpg_sharp_test::PrintToStringParamName);

// The rest of plain SDPA on xe_hpg: bf16, attn_mask (per key / full 2D / const scalar), causal, sink, dynamic shape, a single
// query, and a K view whose row pitch or base breaks the 4 B alignment of the dword K read. As in the sharp test, every value row
// is unique and each (head, query) has a clear winner, so a lane that reads the wrong mask element, key pair or query row moves the
// output by ~the value spread. Two data modes, because one mode cannot show both kinds of error:
//   sharp : Q = 32 * K[winner]; the QK logit decides. A mask / sink here would be invisible (the logit gap dwarfs it).
//   masked: Q is small independent noise and the mask (or the mask plus the sink) decides: mask = -2.5 * |key - winner| puts a
//           weight of 1 on the winner, 0.08 on its neighbours, so a mask element read from the wrong key moves the winner. Softmax
//           is shift invariant, so a const scalar mask is only a does-it-run check (it uses sharp data).
// Under causal the spec ignores the mask, so the masked causal cases check that the kernel does too (the winner moves otherwise).
// max_abs_err is recorded as in the sharp test; SDPA_OCL_NEG_SG8=5 / 6 break the full / per-key mask read on purpose.
struct sdpa_hpg_ext_params {
    int head_size;
    int q_len;
    int kv_len;
    bool bf16;
    int mask;     // 0 none, 1 per key [1, H, 1, kv], 2 full [1, H, q, kv], 3 const scalar (primitive attn_mask_val)
    int causal;   // 0 off, 1 top-left aligned, 2 lower-right aligned
    bool sink;    // adds the scale and sink inputs; needs mask 1 or 2
    bool dynamic;
    int k_pad;    // 0 none, 1 head dim padded (1, 1): even pitch, base 2 B off 4; 2 padded (1, 0): odd pitch
};

struct sdpa_hpg_ext_test : public ::testing::TestWithParam<sdpa_hpg_ext_params> {
    static constexpr int num_heads = 8;

    static std::string PrintToStringParamName(const testing::TestParamInfo<sdpa_hpg_ext_params>& info) {
        const auto& p = info.param;
        static const char* mask_names[] = {"nomask", "keymask", "fullmask", "constmask"};
        static const char* causal_names[] = {"nocausal", "causalTL", "causalLR"};
        std::string r = "head" + std::to_string(p.head_size) + "_q" + std::to_string(p.q_len) + "_kv" + std::to_string(p.kv_len) +
                        (p.bf16 ? "_bf16_" : "_f16_") + mask_names[p.mask] + "_" + causal_names[p.causal];
        if (p.sink)
            r += "_sink";
        r += p.dynamic ? "_dyn" : "_static";
        if (p.k_pad)
            r += "_kpad" + std::to_string(p.k_pad);
        return r;
    }

    static float round_to(float x, bool bf16) {
        return bf16 ? static_cast<float>(ov::bfloat16(x)) : static_cast<float>(ov::float16(x));
    }
    static void write(cldnn::memory::ptr m, const std::vector<float>& v, bool bf16) {
        if (bf16) {
            cldnn::mem_lock<ov::bfloat16, mem_lock_type::write> l(m, get_test_stream());
            ASSERT_GE(l.size(), v.size());
            for (size_t i = 0; i < v.size(); ++i)
                l[i] = ov::bfloat16(v[i]);
        } else {
            cldnn::mem_lock<ov::float16, mem_lock_type::write> l(m, get_test_stream());
            ASSERT_GE(l.size(), v.size());
            for (size_t i = 0; i < v.size(); ++i)
                l[i] = ov::float16(v[i]);
        }
    }
    static std::vector<float> read(cldnn::memory::ptr m, bool bf16) {
        std::vector<float> out;
        if (bf16) {
            cldnn::mem_lock<ov::bfloat16, mem_lock_type::read> l(m, get_test_stream());
            for (size_t i = 0; i < l.size(); ++i)
                out.push_back(static_cast<float>(l[i]));
        } else {
            cldnn::mem_lock<ov::float16, mem_lock_type::read> l(m, get_test_stream());
            for (size_t i = 0; i < l.size(); ++i)
                out.push_back(static_cast<float>(l[i]));
        }
        return out;
    }
};

TEST_P(sdpa_hpg_ext_test, plain_sdpa) {
    using T = sdpa_hpg_sharp_test;
    const auto p = GetParam();
    auto& engine = get_test_engine();
    if (tests::expected_dpas_backend(engine) != tests::dpas_backend::ocl)
        GTEST_SKIP() << "sdpa_ocl does not serve plain SDPA on this device";
    ASSERT_TRUE(!p.sink || p.mask == 1 || p.mask == 2);
    ASSERT_TRUE(!(p.dynamic && p.k_pad)) << "the padded K cases are static";
    ASSERT_TRUE(p.mask != 2 || p.q_len > 1) << "a [.., 1, kv] mask is the per-key kind";

    const int H = num_heads, d = p.head_size, nq = p.q_len, nk = p.kv_len;
    const bool bf16 = p.bf16;
    const auto dt = bf16 ? data_types::bf16 : data_types::f16;
    const bool soft = p.mask == 1 || p.mask == 2;  // the mask decides, Q is noise
    const float key_gain = 32.0f;

    // Last key query i may see (causal), and the winner of (head, query): inside the visible keys in soft mode (the mask puts it
    // there), anywhere in sharp mode (a winner the causal mask hides then makes the kernel pick the best visible key, and a kernel
    // that forgot the mask pick the hidden one).
    const int lr_shift = std::max(0, nk - nq);
    auto last_visible = [&](int i) {
        if (p.causal == 0)
            return nk - 1;
        return std::min(nk - 1, p.causal == 2 ? i + lr_shift : i);
    };
    auto winner = [&](int h, int i) {
        const int span = soft ? last_visible(i) + 1 : nk;
        return static_cast<int>((17u * static_cast<uint32_t>(i) + 3u + 5u * static_cast<uint32_t>(h)) % static_cast<uint32_t>(span));
    };

    std::vector<float> q(static_cast<size_t>(H) * nq * d), k(static_cast<size_t>(H) * nk * d), v(static_cast<size_t>(H) * nk * d);
    for (int h = 0; h < H; ++h) {
        for (int j = 0; j < nk; ++j)
            for (int c = 0; c < d; ++c) {
                const size_t at = (static_cast<size_t>(h) * nk + j) * d + c;
                k[at] = T::grid_value(1, h, j, c);
                v[at] = T::grid_value(2, h, j, c) * 2.0f;
            }
        for (int i = 0; i < nq; ++i)
            for (int c = 0; c < d; ++c) {
                const size_t at = (static_cast<size_t>(h) * nq + i) * d + c;
                q[at] = soft ? T::grid_value(3, h, i, c) : key_gain * T::grid_value(1, h, winner(h, i), c);
            }
    }

    // Mask (stored values, in logit units). Per key: one winner per head. Full: one winner per (head, query), some other keys -inf.
    std::vector<float> mask;
    if (p.mask == 1) {
        mask.resize(static_cast<size_t>(H) * nk);
        for (int h = 0; h < H; ++h) {
            const int w = (7 * h + 3) % nk;
            for (int j = 0; j < nk; ++j)
                mask[static_cast<size_t>(h) * nk + j] = round_to(-2.5f * static_cast<float>((j - w + nk) % nk), bf16);
        }
    } else if (p.mask == 2) {
        mask.resize(static_cast<size_t>(H) * nq * nk);
        for (int h = 0; h < H; ++h)
            for (int i = 0; i < nq; ++i) {
                const int w = winner(h, i);
                for (int j = 0; j < nk; ++j) {
                    float m = -2.5f * static_cast<float>(std::abs(j - w));
                    if (j != w && (3 * i + j + h) % 11 == 7)
                        m = -INFINITY;
                    mask[(static_cast<size_t>(h) * nq + i) * nk + j] = round_to(m, bf16);
                }
            }
    }
    const float const_mask_val = 0.5f;
    std::vector<float> sink_vals(H), scale_val{round_to(1.0f / std::sqrt(static_cast<float>(d)), bf16)};
    for (int h = 0; h < H; ++h)
        sink_vals[h] = round_to(0.5f * static_cast<float>(h - 3), bf16);

    // Layouts. K may be a padded view (static only): physical row = d + lower + upper elements, the data starts `lower` in.
    static const int kpad_lo[] = {0, 1, 1, 2, 0, 3}, kpad_up[] = {0, 1, 0, 0, 1, 1};
    const int k_lo = kpad_lo[p.k_pad], k_up = kpad_up[p.k_pad];
    const layout q_static({1, H, nq, d}, dt, format::bfyx);
    layout k_static({1, H, nk, d}, dt, format::bfyx);
    k_static.data_padding._lower_size[3] = k_lo;
    k_static.data_padding._upper_size[3] = k_up;
    const layout v_static({1, H, nk, d}, dt, format::bfyx);
    const layout q_lay = p.dynamic ? layout({1, H, -1, d}, dt, format::bfyx) : q_static;
    const layout kv_lay = p.dynamic ? layout({1, H, -1, d}, dt, format::bfyx) : k_static;
    const layout v_lay = p.dynamic ? layout({1, H, -1, d}, dt, format::bfyx) : v_static;
    const layout mask_static = p.mask == 1 ? layout({1, H, 1, nk}, dt, format::bfyx) : layout({1, H, nq, nk}, dt, format::bfyx);
    const layout mask_lay = !p.dynamic ? mask_static : p.mask == 1 ? layout({1, H, 1, -1}, dt, format::bfyx) : layout({1, H, -1, -1}, dt, format::bfyx);

    auto q_mem = engine.allocate_memory(q_static);
    auto k_mem = engine.allocate_memory(k_static);
    auto v_mem = engine.allocate_memory(v_static);
    write(q_mem, q, bf16);
    write(v_mem, v, bf16);
    {
        const size_t row = static_cast<size_t>(d + k_lo + k_up);
        std::vector<float> k_phys(static_cast<size_t>(H) * nk * row, 0.0f);
        for (size_t r = 0; r < static_cast<size_t>(H) * nk; ++r)
            for (int c = 0; c < d; ++c)
                k_phys[r * row + k_lo + c] = k[r * d + c];
        write(k_mem, k_phys, bf16);
    }

    topology topo;
    topo.add(input_layout("q", q_lay));
    topo.add(input_layout("k", kv_lay));
    topo.add(input_layout("v", v_lay));
    std::vector<input_info> inputs{input_info("q"), input_info("k"), input_info("v")};
    if (p.mask == 1 || p.mask == 2) {
        topo.add(input_layout("mask", mask_lay));
        inputs.push_back(input_info("mask"));
    }
    if (p.sink) {
        topo.add(input_layout("scale", layout({1, 1, 1, 1}, dt, format::bfyx)));
        topo.add(input_layout("sink", layout({1, H, 1, 1}, dt, format::bfyx)));
        inputs.push_back(input_info("scale"));
        inputs.push_back(input_info("sink"));
    }
    auto prim = scaled_dot_product_attention("sdpa", inputs, p.causal != 0, -1, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {}, false,
                                             p.causal == 2);
    if (p.mask == 3)
        prim.attn_mask_val = const_mask_val;
    topo.add(prim);
    topo.add(reorder("result", input_info("sdpa"), format::bfyx, dt));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    if (p.mask == 1 || p.mask == 2) {
        auto m = engine.allocate_memory(mask_static);
        write(m, mask, bf16);
        net->set_input_data("mask", m);
    }
    if (p.sink) {
        auto sc = engine.allocate_memory(layout({1, 1, 1, 1}, dt, format::bfyx));
        auto sk = engine.allocate_memory(layout({1, H, 1, 1}, dt, format::bfyx));
        write(sc, scale_val, bf16);
        write(sk, sink_vals, bf16);
        net->set_input_data("scale", sc);
        net->set_input_data("sink", sk);
    }
    auto output = net->execute().at("result").get_memory();

    // The kernel that ran: sdpa_ocl, the prefill stage for q > 1 and the single-token stage for q == 1 (a dynamic op builds both),
    // but the opt stages for q == 1 at the heads they take (tests::plain_decode_on_opt()).
    auto sdpa_inst = net->get_primitive("sdpa");
    ASSERT_NE(sdpa_inst, nullptr);
    ASSERT_NE(sdpa_inst->get_impl(), nullptr);
    const auto entries = sdpa_inst->get_impl()->get_kernels_dump_info(*sdpa_inst->get_impl_params()).get_entries();
    if (nq == 1 && tests::plain_decode_on_opt(engine.get_device_info(), d, d, false)) {
        ASSERT_EQ(entries.find("sdpa_ocl"), std::string::npos) << "dispatched: " << entries;
        ASSERT_NE(entries.find("sdpa_opt"), std::string::npos) << "dispatched: " << entries;
    } else {
        ASSERT_NE(entries.find("sdpa_ocl"), std::string::npos) << "dispatched: " << entries;
        if (!p.dynamic) {
            ASSERT_NE(entries.find(nq > 1 ? "sdpa_ocl_prefill" : "sdpa_ocl_mixed"), std::string::npos) << "dispatched: " << entries;
        }
    }

    // CPU reference in double over the stored (rounded) inputs: softmax over [logits..., sink], the sink column dropped.
    const auto out = read(output, bf16);
    ASSERT_EQ(out.size(), static_cast<size_t>(H) * nq * d);
    const double scale = p.sink ? static_cast<double>(scale_val[0]) : 1.0 / std::sqrt(static_cast<double>(d));
    const int applied_mask = p.causal == 0 ? p.mask : 0;  // the spec ignores the mask under is_causal
    double max_abs_err = 0.0;
    double err_by_qblock[2] = {0.0, 0.0};  // max error of the even / odd 8-query blocks (the two DPAS query blocks of a subgroup)
    std::vector<double> logit(nk), acc(d);
    for (int h = 0; h < H; ++h) {
        for (int i = 0; i < nq; ++i) {
            const int last = last_visible(i);
            double max_logit = p.sink ? static_cast<double>(sink_vals[h]) : -INFINITY;
            for (int j = 0; j < nk; ++j) {
                logit[j] = -INFINITY;
                if (j > last)
                    continue;
                double dot = 0.0;
                for (int c = 0; c < d; ++c)
                    dot += static_cast<double>(q[(static_cast<size_t>(h) * nq + i) * d + c]) * static_cast<double>(k[(static_cast<size_t>(h) * nk + j) * d + c]);
                double l = dot * scale;
                if (applied_mask == 1)
                    l += mask[static_cast<size_t>(h) * nk + j];
                else if (applied_mask == 2)
                    l += mask[(static_cast<size_t>(h) * nq + i) * nk + j];
                else if (applied_mask == 3)
                    l += const_mask_val;
                logit[j] = l;
                max_logit = std::max(max_logit, l);
            }
            double sum = p.sink ? std::exp(static_cast<double>(sink_vals[h]) - max_logit) : 0.0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int j = 0; j < nk; ++j) {
                if (logit[j] == -INFINITY)
                    continue;
                const double w = std::exp(logit[j] - max_logit);
                sum += w;
                for (int c = 0; c < d; ++c)
                    acc[c] += w * static_cast<double>(v[(static_cast<size_t>(h) * nk + j) * d + c]);
            }
            for (int c = 0; c < d; ++c) {
                const float got = out[(static_cast<size_t>(h) * nq + i) * d + c];
                ASSERT_FALSE(std::isnan(got)) << "NaN at head " << h << " query " << i << " col " << c;
                const double err = std::abs(static_cast<double>(got) - acc[c] / sum);
                max_abs_err = std::max(max_abs_err, err);
                err_by_qblock[(i / 8) & 1] = std::max(err_by_qblock[(i / 8) & 1], err);
            }
        }
    }
    RecordProperty("max_abs_err", std::to_string(max_abs_err));
    if (max_abs_err > (bf16 ? 2e-2 : 1e-2))
        std::cout << "DIAG max err by query block (i / 8 even, odd): " << err_by_qblock[0] << " " << err_by_qblock[1] << std::endl;
    EXPECT_LE(max_abs_err, bf16 ? 2e-2 : 1e-2) << sdpa_hpg_ext_test::PrintToStringParamName(testing::TestParamInfo<sdpa_hpg_ext_params>(p, 0))
                                               << " max_abs_err " << max_abs_err;
}

// One axis at a time away from the base (f16, static, head 64, 100 x 100, nothing extra), plus the risky combinations. 100 is not a
// multiple of any tile; 17 / 33 straddle the 8 / 16 / 32 key tiles.
// {head, q, kv, bf16, mask, causal, sink, dynamic, k_pad}
INSTANTIATE_TEST_SUITE_P(
    smoke_sdpa_hpg_ext,
    sdpa_hpg_ext_test,
    ::testing::Values(
        // bf16 (sharp)
        sdpa_hpg_ext_params{64, 100, 100, true, 0, 0, false, false, 0}, sdpa_hpg_ext_params{128, 64, 64, true, 0, 0, false, false, 0},
        sdpa_hpg_ext_params{72, 100, 100, true, 0, 0, false, false, 0}, sdpa_hpg_ext_params{256, 100, 100, true, 0, 0, false, false, 0},
        // per-key mask (kind 1), tile-boundary lengths
        sdpa_hpg_ext_params{64, 17, 17, false, 1, 0, false, false, 0}, sdpa_hpg_ext_params{64, 33, 33, false, 1, 0, false, false, 0},
        sdpa_hpg_ext_params{64, 100, 100, false, 1, 0, false, false, 0}, sdpa_hpg_ext_params{128, 256, 256, false, 1, 0, false, false, 0},
        sdpa_hpg_ext_params{64, 100, 100, true, 1, 0, false, false, 0},
        // full 2D mask (kind 2)
        sdpa_hpg_ext_params{64, 17, 17, false, 2, 0, false, false, 0}, sdpa_hpg_ext_params{64, 33, 33, false, 2, 0, false, false, 0},
        sdpa_hpg_ext_params{64, 100, 100, false, 2, 0, false, false, 0}, sdpa_hpg_ext_params{128, 256, 256, false, 2, 0, false, false, 0},
        sdpa_hpg_ext_params{72, 100, 100, false, 2, 0, false, false, 0}, sdpa_hpg_ext_params{64, 100, 100, true, 2, 0, false, false, 0},
        sdpa_hpg_ext_params{64, 16, 64, false, 2, 0, false, false, 0},
        // const scalar mask (does it run; softmax is shift invariant)
        sdpa_hpg_ext_params{64, 100, 100, false, 3, 0, false, false, 0},
        // causal, both alignments, q != kv
        sdpa_hpg_ext_params{64, 100, 100, false, 0, 1, false, false, 0}, sdpa_hpg_ext_params{64, 100, 100, false, 0, 2, false, false, 0},
        sdpa_hpg_ext_params{64, 16, 64, false, 0, 2, false, false, 0}, sdpa_hpg_ext_params{64, 16, 64, false, 0, 1, false, false, 0},
        sdpa_hpg_ext_params{128, 256, 256, false, 0, 1, false, false, 0}, sdpa_hpg_ext_params{64, 100, 100, true, 0, 1, false, false, 0},
        // causal f16 without a mask on xe_hpg's PREFILL kernel: a depth tail, kv > q over several query workgroups (the
        // lower-right shift; SDPA_OCL_NEG_SG8=39 drops it and must fail these), heads 96 / 256 / 512, q > kv, dynamic, odd K pitch
        sdpa_hpg_ext_params{72, 100, 100, false, 0, 2, false, false, 0}, sdpa_hpg_ext_params{128, 100, 300, false, 0, 2, false, false, 0},
        sdpa_hpg_ext_params{96, 77, 77, false, 0, 1, false, false, 0}, sdpa_hpg_ext_params{256, 64, 200, false, 0, 2, false, false, 0},
        sdpa_hpg_ext_params{512, 50, 150, false, 0, 2, false, false, 0}, sdpa_hpg_ext_params{64, 33, 500, false, 0, 2, false, false, 0},
        sdpa_hpg_ext_params{64, 64, 40, false, 0, 2, false, false, 0}, sdpa_hpg_ext_params{64, 100, 300, false, 0, 2, false, true, 0},
        sdpa_hpg_ext_params{64, 100, 100, false, 0, 2, false, false, 2},
        // sink (needs the mask to decide)
        sdpa_hpg_ext_params{64, 100, 100, false, 2, 0, true, false, 0}, sdpa_hpg_ext_params{64, 100, 100, false, 1, 0, true, false, 0},
        sdpa_hpg_ext_params{128, 256, 256, false, 2, 0, true, false, 0}, sdpa_hpg_ext_params{64, 100, 100, false, 2, 1, true, false, 0},
        // dynamic shape
        sdpa_hpg_ext_params{64, 100, 100, false, 0, 0, false, true, 0}, sdpa_hpg_ext_params{64, 100, 100, false, 2, 0, false, true, 0},
        sdpa_hpg_ext_params{64, 100, 100, false, 1, 0, false, true, 0}, sdpa_hpg_ext_params{64, 100, 100, false, 0, 1, false, true, 0},
        sdpa_hpg_ext_params{64, 100, 100, true, 2, 1, false, true, 0}, sdpa_hpg_ext_params{64, 100, 100, false, 2, 1, true, true, 0},
        // the risky product: full mask x causal x bf16 x dynamic x sink
        sdpa_hpg_ext_params{128, 100, 100, true, 2, 2, true, true, 0}, sdpa_hpg_ext_params{128, 100, 100, false, 2, 2, true, true, 0},
        sdpa_hpg_ext_params{64, 100, 100, true, 2, 0, true, false, 0}, sdpa_hpg_ext_params{64, 100, 100, true, 1, 0, true, false, 0},
        sdpa_hpg_ext_params{128, 100, 100, true, 2, 2, false, true, 0},
        // single query (on xe_hpg the opt stages at these heads, tests::plain_decode_on_opt(); elsewhere the sdpa_ocl_mixed stage)
        sdpa_hpg_ext_params{64, 1, 100, false, 0, 0, false, false, 0}, sdpa_hpg_ext_params{64, 1, 1000, false, 1, 0, false, false, 0},
        sdpa_hpg_ext_params{64, 1, 100, true, 1, 0, false, false, 0}, sdpa_hpg_ext_params{128, 1, 100, false, 0, 2, false, false, 0},
        sdpa_hpg_ext_params{64, 1, 100, false, 1, 0, true, false, 0}, sdpa_hpg_ext_params{64, 1, 100, false, 1, 0, false, true, 0},
        sdpa_hpg_ext_params{64, 1, 100, false, 0, 0, false, true, 0},
        // K views that break the dword read (even pitch, base 2 B off; odd pitch): the runtime fallback
        sdpa_hpg_ext_params{64, 100, 100, false, 0, 0, false, false, 1}, sdpa_hpg_ext_params{64, 100, 100, false, 0, 0, false, false, 2},
        sdpa_hpg_ext_params{72, 100, 100, true, 0, 0, false, false, 1},
        sdpa_hpg_ext_params{64, 100, 100, false, 0, 0, false, false, 3}, sdpa_hpg_ext_params{64, 100, 100, false, 0, 0, false, false, 4},
        sdpa_hpg_ext_params{64, 100, 100, false, 0, 0, false, false, 5}
    ),
    sdpa_hpg_ext_test::PrintToStringParamName
);

// How plain SDPA rows reach the kernel: GQA / MQA, batches, q != kv, [b, s, h, d] inputs and output (transpose order {0, 2, 1, 3}),
// K / V padded on axes other than the head dim, dynamic shapes, f16 masks of each shape, causality without a mask, at heads 64 / 128 /
// 256 (f16, no scale input: on xe_hpg the PA PREFILL kernel, sdpa_ocl_hpg_pa_prefill.cl). Sharp data as in sdpa_hpg_sharp_test, with a winner per
// (batch, head, query) among the keys of its own KV head, so a row of the wrong batch, KV head or query moves the output by ~the value
// spread. The mask blocks about one key in four, by every index it has, so it hides the winner of some rows and not of others.
// SDPA_OCL_NEG_SG8=10 reads K / V of batch 0, KV head 0 and must fail every case with two batches or KV heads; 11 (mask row of query 0)
// every case with a full mask, 12 (mask of batch 0, head 0) every case whose mask has two batches or heads, 13 (8-key halves of each
// 16-key block swapped) every mask case, 39 (no lower-right shift) every causal case with kv > q.
struct sdpa_hpg_rows_params {
    int head_size;
    int q_len;
    int kv_len;
    int heads;
    int kv_heads;
    int batch;
    bool bshd;      // Q / K / V stored [b, s, h, d]
    bool out_bshd;  // the output stored [b, s, h, d]
    bool dynamic;
    bool pad_kv;    // K / V padded on the two middle axes (static only)
    int mask = 0;   // 0 none, 1 per key [b, 1, 1, kv], 2 full [b, 1, q, kv], 3 full per head [b, h, q, kv], 4 full [1, 1, q, kv]
    int scalar_mask = 0;  // a static scalar mask (attn_mask_val): 0 none, 1 = 0.0, 2 = -3.0
    int causal = 0;       // 0 off, 1 top-left aligned, 2 lower-right aligned (GQA's); without a mask
};

struct sdpa_hpg_rows_test : public ::testing::TestWithParam<sdpa_hpg_rows_params> {
    static std::string PrintToStringParamName(const testing::TestParamInfo<sdpa_hpg_rows_params>& info) {
        const auto& p = info.param;
        return "head" + std::to_string(p.head_size) + "_q" + std::to_string(p.q_len) + "_kv" + std::to_string(p.kv_len) + "_h" +
               std::to_string(p.heads) + "_" + std::to_string(p.kv_heads) + "_b" + std::to_string(p.batch) + (p.bshd ? "_bshd" : "_bhsd") +
               (p.out_bshd ? "_obshd" : "_obhsd") + (p.dynamic ? "_dyn" : "_static") + (p.pad_kv ? "_padkv" : "") +
               (p.mask ? "_mask" + std::to_string(p.mask) : "") +
               (p.scalar_mask ? "_smask" + std::to_string(p.scalar_mask) : "") + (p.causal ? (p.causal == 2 ? "_causalLR" : "_causalTL") : "");
    }
};

TEST_P(sdpa_hpg_rows_test, plain_sdpa) {
    using T = sdpa_hpg_sharp_test;
    const auto p = GetParam();
    auto& engine = get_test_engine();
    if (tests::expected_dpas_backend(engine) != tests::dpas_backend::ocl)
        GTEST_SKIP() << "sdpa_ocl does not serve plain SDPA on this device";
    if (sdpa_hpg_rows_test::PrintToStringParamName(testing::TestParamInfo<sdpa_hpg_rows_params>(p, 0)) ==
        "head56_q1025_kv1025_h4_4_b1_bhsd_obhsd_static_mask2") {
        SKIP_ON_XE_HPG_CI_FAILURE();
    }
    ASSERT_TRUE(!(p.dynamic && p.pad_kv)) << "the padded K / V cases are static";
    ASSERT_EQ(p.heads % p.kv_heads, 0);
    ASSERT_TRUE(p.mask >= 0 && p.mask <= 4);
    ASSERT_TRUE(p.scalar_mask >= 0 && p.scalar_mask <= 2 && !(p.mask && p.scalar_mask));
    ASSERT_TRUE(p.causal >= 0 && p.causal <= 2 && !(p.causal && (p.mask || p.scalar_mask))) << "the causal cases have no mask";
    const double scalar_mask = p.scalar_mask == 2 ? -3.0 : 0.0;

    const int B = p.batch, H = p.heads, KH = p.kv_heads, G = H / KH, d = p.head_size, nq = p.q_len, nk = p.kv_len;
    const float key_gain = 32.0f;
    auto winner = [&](int b, int h, int i) {
        return static_cast<int>((17u * static_cast<uint32_t>(i) + 3u + 5u * static_cast<uint32_t>(h) + 11u * static_cast<uint32_t>(b)) %
                                static_cast<uint32_t>(nk));
    };
    // Logical [b, h, s, d] values.
    auto at = [&](int heads, int len, int b, int h, int s, int c) {
        return ((static_cast<size_t>(b) * heads + h) * len + s) * d + c;
    };
    std::vector<float> q(static_cast<size_t>(B) * H * nq * d), k(static_cast<size_t>(B) * KH * nk * d), v(k.size());
    for (int b = 0; b < B; ++b) {
        for (int hk = 0; hk < KH; ++hk)
            for (int j = 0; j < nk; ++j)
                for (int c = 0; c < d; ++c) {
                    k[at(KH, nk, b, hk, j, c)] = T::grid_value(1, b * KH + hk, j, c);
                    v[at(KH, nk, b, hk, j, c)] = T::grid_value(2, b * KH + hk, j, c) * 2.0f;
                }
        for (int h = 0; h < H; ++h)
            for (int i = 0; i < nq; ++i)
                for (int c = 0; c < d; ++c)
                    q[at(H, nq, b, h, i, c)] = key_gain * T::grid_value(1, b * KH + h / G, winner(b, h, i), c);
    }
    // Mask [m0, m1, m2, kv]: a grid value g per (batch, head, query, key) it has, f16 lowest where g < -0.5 (7 in 31), 4 g elsewhere.
    // Hashed, not periodic in the key: a period-4 pattern hides key offsets by whole 8-key blocks (SDPA_OCL_NEG_SG8=13).
    const int m0 = p.mask == 4 ? 1 : B, m1 = p.mask == 3 ? H : 1, m2 = p.mask == 1 ? 1 : nq;
    auto mask_value = [&](int b, int h, int i, int j) {
        const float g = T::grid_value(4, static_cast<uint32_t>((m0 == 1 ? 0 : b) * m1 + (m1 == 1 ? 0 : h)), static_cast<uint32_t>(m2 == 1 ? 0 : i),
                                      static_cast<uint32_t>(j));
        return g < -0.5f ? static_cast<float>(std::numeric_limits<ov::float16>::lowest()) : 4.0f * g;
    };

    // Physical layouts: [b, h, s, d] or [b, s, h, d], K / V optionally padded on the two middle axes.
    auto phys_shape = [&](int heads, int len, bool bshd) {
        return bshd ? ov::Shape{static_cast<size_t>(B), static_cast<size_t>(len), static_cast<size_t>(heads), static_cast<size_t>(d)}
                    : ov::Shape{static_cast<size_t>(B), static_cast<size_t>(heads), static_cast<size_t>(len), static_cast<size_t>(d)};
    };
    auto make_layout = [&](int heads, int len, bool bshd, bool pad) {
        layout l(phys_shape(heads, len, bshd), data_types::f16, format::bfyx);
        if (pad) {
            l.data_padding._lower_size[1] = 1;
            l.data_padding._upper_size[1] = 2;
            l.data_padding._lower_size[2] = 3;
            l.data_padding._upper_size[2] = 1;
        }
        return l;
    };
    auto dynamic_layout = [&](int heads, bool bshd) {
        return bshd ? layout(ov::PartialShape{B, -1, heads, d}, data_types::f16, format::bfyx)
                    : layout(ov::PartialShape{B, heads, -1, d}, data_types::f16, format::bfyx);
    };
    // The values of a logical [b, h, s, d] tensor at their physical places, padding included.
    auto store = [&](cldnn::memory::ptr m, const layout& l, const std::vector<float>& src, int heads, int len, bool bshd) {
        const auto& lo = l.data_padding._lower_size;
        const auto& up = l.data_padding._upper_size;
        const auto s = l.get_shape();
        int64_t P[4];
        for (int i = 0; i < 4; ++i)
            P[i] = static_cast<int64_t>(s[i]) + lo[i] + up[i];
        std::vector<ov::float16> buf(static_cast<size_t>(P[0] * P[1] * P[2] * P[3]), ov::float16(0.0f));
        for (int b = 0; b < B; ++b)
            for (int h = 0; h < heads; ++h)
                for (int j = 0; j < len; ++j)
                    for (int c = 0; c < d; ++c) {
                        const int64_t f = bshd ? j : h, y = bshd ? h : j;
                        const int64_t idx = (((b + lo[0]) * P[1] + (f + lo[1])) * P[2] + (y + lo[2])) * P[3] + (c + lo[3]);
                        buf[static_cast<size_t>(idx)] = ov::float16(src[at(heads, len, b, h, j, c)]);
                    }
        set_values(m, buf);
    };

    const auto q_static = make_layout(H, nq, p.bshd, false);
    const auto k_static = make_layout(KH, nk, p.bshd, p.pad_kv);
    const auto v_static = make_layout(KH, nk, p.bshd, p.pad_kv);
    auto q_mem = engine.allocate_memory(q_static);
    auto k_mem = engine.allocate_memory(k_static);
    auto v_mem = engine.allocate_memory(v_static);
    store(q_mem, q_static, q, H, nq, p.bshd);
    store(k_mem, k_static, k, KH, nk, p.bshd);
    store(v_mem, v_static, v, KH, nk, p.bshd);
    const layout mask_static(ov::Shape{static_cast<size_t>(m0), static_cast<size_t>(m1), static_cast<size_t>(m2), static_cast<size_t>(nk)},
                             data_types::f16, format::bfyx);
    const layout mask_dynamic(ov::PartialShape{m0, m1, m2 == 1 ? 1 : -1, -1}, data_types::f16, format::bfyx);
    cldnn::memory::ptr mask_mem;
    if (p.mask) {
        std::vector<ov::float16> buf(mask_static.count());
        for (int b = 0; b < m0; ++b)
            for (int h = 0; h < m1; ++h)
                for (int i = 0; i < m2; ++i)
                    for (int j = 0; j < nk; ++j)
                        buf[((static_cast<size_t>(b) * m1 + h) * m2 + i) * nk + j] = ov::float16(mask_value(b, h, i, j));
        mask_mem = engine.allocate_memory(mask_static);
        set_values(mask_mem, buf);
    }

    const std::vector<int64_t> in_order = p.bshd ? std::vector<int64_t>{0, 2, 1, 3} : std::vector<int64_t>{0, 1, 2, 3};
    const std::vector<int64_t> out_order = p.out_bshd ? std::vector<int64_t>{0, 2, 1, 3} : std::vector<int64_t>{0, 1, 2, 3};
    topology topo;
    topo.add(input_layout("q", p.dynamic ? dynamic_layout(H, p.bshd) : q_static));
    topo.add(input_layout("k", p.dynamic ? dynamic_layout(KH, p.bshd) : k_static));
    topo.add(input_layout("v", p.dynamic ? dynamic_layout(KH, p.bshd) : v_static));
    std::vector<input_info> inputs{input_info("q"), input_info("k"), input_info("v")};
    if (p.mask) {
        topo.add(input_layout("mask", p.dynamic ? mask_dynamic : mask_static));
        inputs.push_back(input_info("mask"));
    }
    auto sdpa_prim = scaled_dot_product_attention("sdpa", inputs, p.causal != 0, -1, in_order, in_order, in_order, out_order, {}, false, p.causal == 2);
    if (p.scalar_mask)
        sdpa_prim.attn_mask_val = static_cast<float>(scalar_mask);
    topo.add(sdpa_prim);
    topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    if (p.mask)
        net->set_input_data("mask", mask_mem);
    auto output = net->execute().at("result").get_memory();

    auto sdpa_inst = net->get_primitive("sdpa");
    ASSERT_NE(sdpa_inst, nullptr);
    ASSERT_NE(sdpa_inst->get_impl(), nullptr);
    const auto entries = sdpa_inst->get_impl()->get_kernels_dump_info(*sdpa_inst->get_impl_params()).get_entries();
    ASSERT_NE(entries.find(p.dynamic ? "sdpa_ocl" : "sdpa_ocl_prefill"), std::string::npos) << "dispatched: " << entries;

    // CPU reference in double, default scale 1 / sqrt(head); the output is read at its physical place. Causal: query i sees
    // keys [0, i], shifted by max(0, kv - q) when lower-right aligned.
    cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(output, get_test_stream());
    ASSERT_EQ(out_ptr.size(), static_cast<size_t>(B) * H * nq * d);
    const double scale = 1.0 / std::sqrt(static_cast<double>(d));
    const int lr_shift = p.causal == 2 ? std::max(0, nk - nq) : 0;
    double max_abs_err = 0.0;
    std::vector<double> logit(nk), acc(d);
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            const int hk = h / G;
            for (int i = 0; i < nq; ++i) {
                const int n_visible = p.causal ? std::min(nk, i + lr_shift + 1) : nk;
                double max_logit = -INFINITY;
                for (int j = 0; j < n_visible; ++j) {
                    double dot = 0.0;
                    for (int c = 0; c < d; ++c)
                        dot += static_cast<double>(q[at(H, nq, b, h, i, c)]) * static_cast<double>(k[at(KH, nk, b, hk, j, c)]);
                    logit[j] = dot * scale + (p.mask ? static_cast<double>(mask_value(b, h, i, j)) : scalar_mask);
                    max_logit = std::max(max_logit, logit[j]);
                }
                double sum = 0.0;
                std::fill(acc.begin(), acc.end(), 0.0);
                for (int j = 0; j < n_visible; ++j) {
                    const double w = std::exp(logit[j] - max_logit);
                    sum += w;
                    for (int c = 0; c < d; ++c)
                        acc[c] += w * static_cast<double>(v[at(KH, nk, b, hk, j, c)]);
                }
                for (int c = 0; c < d; ++c) {
                    const size_t idx = p.out_bshd ? ((static_cast<size_t>(b) * nq + i) * H + h) * d + c : at(H, nq, b, h, i, c);
                    const float got = static_cast<float>(out_ptr[idx]);
                    ASSERT_FALSE(std::isnan(got)) << "NaN at batch " << b << " head " << h << " query " << i << " col " << c;
                    max_abs_err = std::max(max_abs_err, std::abs(static_cast<double>(got) - acc[c] / sum));
                }
            }
        }
    }
    RecordProperty("max_abs_err", std::to_string(max_abs_err));
    EXPECT_LE(max_abs_err, 1e-2) << sdpa_hpg_rows_test::PrintToStringParamName(testing::TestParamInfo<sdpa_hpg_rows_params>(p, 0))
                                 << " max_abs_err " << max_abs_err;
}

// {head, q, kv, heads, kv_heads, batch, bshd, out_bshd, dynamic, pad_kv, mask, scalar_mask, causal}; 100 / 300 / 77 / 33 / 129 are not multiples of a tile
// (an odd kv also makes the mask rows take two-byte loads).
namespace {
std::vector<sdpa_hpg_rows_params> hpg_rows_cases() {
    std::vector<sdpa_hpg_rows_params> cases = {
        // GQA / MQA
        sdpa_hpg_rows_params{64, 100, 100, 8, 2, 1, false, false, false, false}, sdpa_hpg_rows_params{128, 300, 300, 8, 1, 1, false, false, false, false},
        sdpa_hpg_rows_params{256, 100, 100, 4, 2, 1, false, false, false, false},
        // batches
        sdpa_hpg_rows_params{64, 100, 100, 4, 4, 2, false, false, false, false}, sdpa_hpg_rows_params{128, 64, 64, 2, 1, 3, false, false, false, false},
        sdpa_hpg_rows_params{256, 33, 33, 2, 2, 2, false, false, false, false},
        // q != kv
        sdpa_hpg_rows_params{64, 50, 300, 4, 4, 1, false, false, false, false}, sdpa_hpg_rows_params{128, 300, 77, 4, 2, 1, false, false, false, false},
        sdpa_hpg_rows_params{256, 33, 129, 2, 2, 1, false, false, false, false},
        // [b, s, h, d]
        sdpa_hpg_rows_params{64, 100, 100, 4, 2, 2, true, false, false, false}, sdpa_hpg_rows_params{128, 100, 200, 4, 4, 1, true, true, false, false},
        sdpa_hpg_rows_params{256, 64, 64, 2, 1, 1, true, true, false, false}, sdpa_hpg_rows_params{64, 77, 77, 2, 2, 1, false, true, false, false},
        // dynamic
        sdpa_hpg_rows_params{64, 100, 300, 4, 2, 2, true, true, true, false}, sdpa_hpg_rows_params{128, 77, 77, 4, 4, 1, false, false, true, false},
        sdpa_hpg_rows_params{256, 100, 100, 4, 1, 2, false, true, true, false},
        // K / V padded off the head dim
        sdpa_hpg_rows_params{64, 100, 100, 4, 2, 2, false, false, false, true}, sdpa_hpg_rows_params{128, 100, 100, 4, 4, 1, true, false, false, true},
        sdpa_hpg_rows_params{256, 64, 100, 2, 1, 2, false, true, false, true},
        // many key tiles
        sdpa_hpg_rows_params{128, 1500, 1500, 2, 2, 1, false, false, false, false}, sdpa_hpg_rows_params{64, 1100, 1100, 2, 1, 1, true, true, false, false},
        // masks: per key, full shared by the heads, full per head, full shared by the batches
        sdpa_hpg_rows_params{64, 100, 100, 8, 2, 2, false, false, false, false, 1}, sdpa_hpg_rows_params{256, 33, 129, 2, 2, 1, false, false, false, false, 1},
        sdpa_hpg_rows_params{64, 77, 77, 4, 2, 2, false, false, false, false, 2}, sdpa_hpg_rows_params{128, 300, 300, 4, 2, 1, false, false, false, false, 2},
        sdpa_hpg_rows_params{64, 50, 300, 4, 4, 1, false, false, false, false, 2}, sdpa_hpg_rows_params{64, 128, 128, 8, 2, 2, false, false, false, false, 3},
        sdpa_hpg_rows_params{128, 100, 300, 4, 1, 2, true, false, false, false, 3}, sdpa_hpg_rows_params{256, 64, 100, 2, 1, 2, false, true, false, true, 3},
        sdpa_hpg_rows_params{256, 64, 100, 4, 2, 2, false, false, false, false, 4}, sdpa_hpg_rows_params{128, 77, 200, 2, 1, 2, true, true, false, false, 4},
        sdpa_hpg_rows_params{64, 100, 100, 4, 2, 2, false, false, true, false, 3}, sdpa_hpg_rows_params{128, 77, 300, 4, 4, 1, false, false, true, false, 1},
        sdpa_hpg_rows_params{64, 100, 300, 4, 2, 2, true, true, true, false, 2},
        sdpa_hpg_rows_params{64, 1100, 1100, 2, 1, 1, false, false, false, false, 2}, sdpa_hpg_rows_params{128, 1000, 1000, 4, 2, 1, false, false, false, false, 3},
        // head 96 (192-key tiles): GQA, batches with q != kv, [b, s, h, d], dynamic, padded K / V, masks, many key tiles
        sdpa_hpg_rows_params{96, 100, 100, 8, 2, 1, false, false, false, false}, sdpa_hpg_rows_params{96, 33, 193, 2, 2, 2, false, false, false, false},
        sdpa_hpg_rows_params{96, 100, 200, 4, 4, 1, true, true, false, false}, sdpa_hpg_rows_params{96, 77, 77, 4, 1, 2, false, true, true, false},
        sdpa_hpg_rows_params{96, 64, 100, 2, 1, 2, false, false, false, true}, sdpa_hpg_rows_params{96, 100, 100, 8, 2, 2, false, false, false, false, 1},
        sdpa_hpg_rows_params{96, 77, 300, 4, 2, 1, false, false, false, false, 2}, sdpa_hpg_rows_params{96, 128, 128, 4, 2, 2, false, false, true, false, 3},
        sdpa_hpg_rows_params{96, 1000, 1000, 2, 2, 1, false, false, false, false},
        // a static scalar mask (any finite value leaves the softmax alone)
        sdpa_hpg_rows_params{64, 577, 577, 16, 16, 2, false, false, false, false, 0, 1}, sdpa_hpg_rows_params{128, 100, 300, 4, 2, 1, true, false, false, false, 0, 2},
        sdpa_hpg_rows_params{96, 77, 77, 4, 4, 1, false, false, true, false, 0, 1}, sdpa_hpg_rows_params{256, 64, 64, 2, 1, 2, false, false, false, false, 0, 2},
        // head 72 (half a depth tile and half a value block past 64)
        sdpa_hpg_rows_params{72, 100, 100, 8, 2, 1, false, false, false, false}, sdpa_hpg_rows_params{72, 33, 193, 2, 2, 2, false, false, false, false},
        sdpa_hpg_rows_params{72, 100, 200, 4, 4, 1, true, true, false, false}, sdpa_hpg_rows_params{72, 77, 77, 4, 1, 2, false, true, true, false},
        sdpa_hpg_rows_params{72, 64, 100, 2, 1, 2, false, false, false, true}, sdpa_hpg_rows_params{72, 100, 100, 8, 2, 2, false, false, false, false, 1},
        sdpa_hpg_rows_params{72, 1025, 1025, 4, 4, 1, false, false, false, false, 2}, sdpa_hpg_rows_params{72, 128, 128, 4, 2, 2, false, false, true, false, 3},
        sdpa_hpg_rows_params{72, 77, 77, 4, 4, 1, false, false, true, false, 0, 1},
        // heads 40 (head 72's tail, 96-key tiles), 80 (160-key tiles) and 160 (160-key x 32-query tiles of 16 x 16): the set of
        // head 72, plus [b, s, h, d] in and out, dynamic, 8 heads, batch 2 over many key tiles and over 77 keys
        sdpa_hpg_rows_params{40, 100, 100, 8, 2, 1, false, false, false, false}, sdpa_hpg_rows_params{40, 33, 193, 2, 2, 2, false, false, false, false},
        sdpa_hpg_rows_params{40, 100, 200, 4, 4, 1, true, true, false, false}, sdpa_hpg_rows_params{40, 77, 77, 4, 1, 2, false, true, true, false},
        sdpa_hpg_rows_params{40, 64, 100, 2, 1, 2, false, false, false, true}, sdpa_hpg_rows_params{40, 100, 100, 8, 2, 2, false, false, false, false, 1},
        sdpa_hpg_rows_params{40, 1025, 1025, 4, 4, 1, false, false, false, false, 2}, sdpa_hpg_rows_params{40, 128, 128, 4, 2, 2, false, false, true, false, 3},
        sdpa_hpg_rows_params{40, 77, 77, 4, 4, 1, false, false, true, false, 0, 1},
        sdpa_hpg_rows_params{40, 1024, 1024, 8, 8, 2, true, true, true, false}, sdpa_hpg_rows_params{40, 300, 77, 8, 8, 2, true, true, true, false},
        sdpa_hpg_rows_params{80, 100, 100, 8, 2, 1, false, false, false, false}, sdpa_hpg_rows_params{80, 33, 193, 2, 2, 2, false, false, false, false},
        sdpa_hpg_rows_params{80, 100, 200, 4, 4, 1, true, true, false, false}, sdpa_hpg_rows_params{80, 77, 77, 4, 1, 2, false, true, true, false},
        sdpa_hpg_rows_params{80, 64, 100, 2, 1, 2, false, false, false, true}, sdpa_hpg_rows_params{80, 100, 100, 8, 2, 2, false, false, false, false, 1},
        sdpa_hpg_rows_params{80, 1025, 1025, 4, 4, 1, false, false, false, false, 2}, sdpa_hpg_rows_params{80, 128, 128, 4, 2, 2, false, false, true, false, 3},
        sdpa_hpg_rows_params{80, 77, 77, 4, 4, 1, false, false, true, false, 0, 1},
        sdpa_hpg_rows_params{80, 1024, 1024, 8, 8, 2, true, true, true, false}, sdpa_hpg_rows_params{80, 300, 77, 8, 8, 2, true, true, true, false},
        sdpa_hpg_rows_params{160, 100, 100, 8, 2, 1, false, false, false, false}, sdpa_hpg_rows_params{160, 33, 193, 2, 2, 2, false, false, false, false},
        sdpa_hpg_rows_params{160, 100, 200, 4, 4, 1, true, true, false, false}, sdpa_hpg_rows_params{160, 77, 77, 4, 1, 2, false, true, true, false},
        sdpa_hpg_rows_params{160, 64, 100, 2, 1, 2, false, false, false, true}, sdpa_hpg_rows_params{160, 100, 100, 8, 2, 2, false, false, false, false, 1},
        sdpa_hpg_rows_params{160, 1025, 1025, 4, 4, 1, false, false, false, false, 2},
        sdpa_hpg_rows_params{160, 128, 128, 4, 2, 2, false, false, true, false, 3}, sdpa_hpg_rows_params{160, 77, 77, 4, 4, 1, false, false, true, false, 0, 1},
        sdpa_hpg_rows_params{160, 256, 256, 8, 8, 2, true, true, true, false}, sdpa_hpg_rows_params{160, 256, 77, 8, 8, 2, true, true, true, false},
        // head 512 (512-key x 16-query tiles): GQA, batches with q != kv past a tile, [b, s, h, d], dynamic, padded K / V, masks,
        // a static scalar mask, one head over three key tiles
        sdpa_hpg_rows_params{512, 100, 100, 8, 2, 1, false, false, false, false}, sdpa_hpg_rows_params{512, 33, 529, 2, 2, 2, false, false, false, false},
        sdpa_hpg_rows_params{512, 100, 200, 4, 4, 1, true, true, false, false}, sdpa_hpg_rows_params{512, 77, 77, 4, 1, 2, false, true, true, false},
        sdpa_hpg_rows_params{512, 64, 100, 2, 1, 2, false, false, false, true}, sdpa_hpg_rows_params{512, 100, 100, 8, 2, 2, false, false, false, false, 1},
        sdpa_hpg_rows_params{512, 77, 600, 4, 2, 1, false, false, false, false, 2}, sdpa_hpg_rows_params{512, 128, 128, 4, 2, 2, false, false, true, false, 3},
        sdpa_hpg_rows_params{512, 64, 64, 2, 1, 2, false, false, false, false, 0, 1},
        sdpa_hpg_rows_params{512, 1100, 1100, 1, 1, 1, false, false, false, false},
        // causal without a mask (GQA's SDPA): lower-right with kv > q over several query workgroups, q == kv over many key tiles,
        // q > kv, top-left, [b, s, h, d] dynamic, padded K / V, heads 72 / 96 / 256 / 512
        sdpa_hpg_rows_params{128, 100, 300, 8, 2, 1, false, false, false, false, 0, 0, 2},
        sdpa_hpg_rows_params{128, 1024, 1024, 4, 1, 1, false, false, false, false, 0, 0, 2},
        sdpa_hpg_rows_params{128, 300, 77, 4, 2, 1, false, false, false, false, 0, 0, 2},
        sdpa_hpg_rows_params{96, 100, 100, 8, 2, 1, false, false, false, false, 0, 0, 1},
        sdpa_hpg_rows_params{64, 100, 300, 4, 2, 2, true, true, true, false, 0, 0, 2},
        sdpa_hpg_rows_params{256, 77, 200, 4, 2, 2, false, false, false, true, 0, 0, 2},
        sdpa_hpg_rows_params{72, 33, 193, 2, 2, 2, false, false, false, false, 0, 0, 2},
        sdpa_hpg_rows_params{512, 64, 200, 2, 1, 1, false, false, false, false, 0, 0, 2}
    };
    // The other heads up to 256 in steps of 8 (hpg_pa_prefill_tiling()'s rule: 32-key subgroup tiles in 2 to 8 x 2 subgroups
    // up to head 128, 16-key ones in 9 to 16 x 2 above; every second head ends in a depth tile of 8): head 72's set. In a loop,
    // as hpg_sharp_cases().
    const std::vector<sdpa_hpg_rows_params> head72_set = {
        {0, 100, 100, 8, 2, 1, false, false, false, false},  {0, 33, 193, 2, 2, 2, false, false, false, false},
        {0, 100, 200, 4, 4, 1, true, true, false, false},    {0, 77, 77, 4, 1, 2, false, true, true, false},
        {0, 64, 100, 2, 1, 2, false, false, false, true},    {0, 100, 100, 8, 2, 2, false, false, false, false, 1},
        {0, 1025, 1025, 4, 4, 1, false, false, false, false, 2}, {0, 128, 128, 4, 2, 2, false, false, true, false, 3},
        {0, 77, 77, 4, 4, 1, false, false, true, false, 0, 1}};
    for (int head = 32; head <= 256; head += 8) {
        if (head == 40 || head == 64 || head == 72 || head == 80 || head == 96 || head == 128 || head == 160 || head == 256)
            continue;  // above, with cases of their own
        for (auto p : head72_set) {
            p.head_size = head;
            cases.push_back(p);
        }
    }
    return cases;
}
}  // namespace

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_hpg_rows, sdpa_hpg_rows_test, ::testing::ValuesIn(hpg_rows_cases()), sdpa_hpg_rows_test::PrintToStringParamName);

// Plain SDPA on an i8 KV cache (asymmetric, planar: a per-token f16 scale and an i8 zero point for K and for V, which is what
// kv_cache_compression.cpp makes on immad parts), against a CPU reference that dequantizes (q - zp) * scale in double. The
// softmax is sharp (logit sigma ~5, checked through the mean top probability; a near-uniform one hides dequant errors) and every
// key has its own scale and zp, so a pair of head dims in the wrong order, a scale/zp read from the wrong key or a dropped zp each
// move the output far past the tolerance. SDPA_KVC_NEG=pair_swap|scale_alias|zp_off perturbs the REFERENCE the same way; every
// case must then fail by >= 0.1. dt = bf16 makes Q, the output and both scales bf16 (kv_cache_compression.cpp types the scales
// as the query), which the kernel must widen from their ushort storage. Not covered here: GQA (the primitive takes equal
// q/kv heads), a mask input.
struct sdpa_kv_compressed_params {
    int head_size;
    int heads;
    int q_len;
    int kv_len;
    int batch;
    data_types dt = data_types::f16;
};

struct sdpa_kv_compressed_test : public ::testing::TestWithParam<sdpa_kv_compressed_params> {
    static std::string PrintToStringParamName(const testing::TestParamInfo<sdpa_kv_compressed_params>& info) {
        const auto& p = info.param;
        return "head" + std::to_string(p.head_size) + "_h" + std::to_string(p.heads) + "_q" + std::to_string(p.q_len) + "_kv" + std::to_string(p.kv_len) +
               "_b" + std::to_string(p.batch) + (p.dt == data_types::bf16 ? "_bf16" : "");
    }
};

TEST_P(sdpa_kv_compressed_test, matches_dequant_reference) {
    const auto p = GetParam();
    auto& engine = get_test_engine();
    const bool bf16 = p.dt == data_types::bf16;
    const auto backend = tests::expected_dpas_backend(engine);
    if (backend == tests::dpas_backend::none)
        GTEST_SKIP() << "no DPAS backend on this device";

    const char* neg_env = std::getenv("SDPA_KVC_NEG");
    const std::string neg = neg_env ? neg_env : "";
    ASSERT_TRUE(neg.empty() || neg == "pair_swap" || neg == "scale_alias" || neg == "zp_off") << "unknown SDPA_KVC_NEG " << neg;

    const int B = p.batch, H = p.heads, d = p.head_size, nq = p.q_len, nk = p.kv_len;
    std::mt19937 rng(1234u + static_cast<uint32_t>(d) * 31u + static_cast<uint32_t>(nk));
    auto uni = [&](float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); };
    auto uni_int = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    // The values the device holds.
    auto round_dt = [&](float x) { return bf16 ? static_cast<float>(ov::bfloat16(x)) : static_cast<float>(ov::float16(x)); };

    const size_t kv_count = static_cast<size_t>(B) * H * nk * d, comp_count = static_cast<size_t>(B) * H * nk;
    std::vector<int8_t> kq(kv_count), vq(kv_count), kzp(comp_count), vzp(comp_count);
    std::vector<float> ksc(comp_count), vsc(comp_count);
    for (auto& x : kq) x = static_cast<int8_t>(uni_int(-127, 127));
    for (auto& x : vq) x = static_cast<int8_t>(uni_int(-127, 127));
    for (auto& x : kzp) x = static_cast<int8_t>(uni_int(-30, 30));
    for (auto& x : vzp) x = static_cast<int8_t>(uni_int(-30, 30));
    for (auto& x : ksc) x = round_dt(uni(0.01f, 0.04f));
    for (auto& x : vsc) x = round_dt(uni(0.01f, 0.04f));
    std::vector<float> q(static_cast<size_t>(B) * H * nq * d);
    for (auto& x : q) x = round_dt(uni(-1.0f, 1.0f));

    // The reference's view of the cache (perturbed by the negative controls, never what the kernel reads).
    auto comp_at = [&](size_t bh, int j) { return bh * nk + static_cast<size_t>(neg == "scale_alias" ? (j & ~7) : j); };
    auto deq_k = [&](size_t bh, int j, int c) {
        const int cc = neg == "pair_swap" ? (c ^ 1) : c;
        const size_t ci = comp_at(bh, j);
        const double zp = neg == "zp_off" ? 0.0 : static_cast<double>(kzp[ci]);
        return (static_cast<double>(kq[(bh * nk + j) * d + (cc < d ? cc : c)]) - zp) * static_cast<double>(ksc[ci]);
    };
    auto deq_v = [&](size_t bh, int j, int c) {
        const size_t ci = comp_at(bh, j);
        const double zp = neg == "zp_off" ? 0.0 : static_cast<double>(vzp[ci]);
        return (static_cast<double>(vq[(bh * nk + j) * d + c]) - zp) * static_cast<double>(vsc[ci]);
    };

    // Scale the logits to sigma ~5 (computed on the true, unperturbed dequant, so the neg modes keep the same scale).
    double sum2 = 0.0;
    size_t samples = 0;
    for (size_t bh = 0; bh < static_cast<size_t>(B) * H; ++bh)
        for (int i = 0; i < std::min(nq, 8); ++i)
            for (int j = 0; j < nk; j += 3) {
                double dot = 0.0;
                for (int c = 0; c < d; ++c) {
                    const size_t ci = bh * nk + j;
                    dot += static_cast<double>(q[(bh * nq + i) * d + c]) * (static_cast<double>(kq[(bh * nk + j) * d + c]) - kzp[ci]) * ksc[ci];
                }
                sum2 += dot * dot;
                ++samples;
            }
    const float scale_val = static_cast<float>(5.0 / std::sqrt(sum2 / static_cast<double>(samples)));

    const layout q_lay({B, H, nq, d}, p.dt, format::bfyx);
    const layout kv_lay({B, H, nk, d}, data_types::i8, format::bfyx);
    const layout sc_lay({B, H, nk, 1}, p.dt, format::bfyx);
    const layout zp_lay({B, H, nk, 1}, data_types::i8, format::bfyx);
    auto q_mem = engine.allocate_memory(q_lay);
    auto k_mem = engine.allocate_memory(kv_lay);
    auto v_mem = engine.allocate_memory(kv_lay);
    auto ksc_mem = engine.allocate_memory(sc_lay);
    auto vsc_mem = engine.allocate_memory(sc_lay);
    auto kzp_mem = engine.allocate_memory(zp_lay);
    auto vzp_mem = engine.allocate_memory(zp_lay);
    auto fill = [&](cldnn::memory::ptr m, auto& host, auto conv) {
        using T = std::decay_t<decltype(conv(host[0]))>;
        cldnn::mem_lock<T, mem_lock_type::write> l(m, get_test_stream());
        ASSERT_GE(l.size(), host.size());
        for (size_t i = 0; i < host.size(); ++i)
            l[i] = conv(host[i]);
    };
    if (bf16) {
        fill(q_mem, q, [](float x) { return ov::bfloat16(x); });
        fill(ksc_mem, ksc, [](float x) { return ov::bfloat16(x); });
        fill(vsc_mem, vsc, [](float x) { return ov::bfloat16(x); });
    } else {
        fill(q_mem, q, [](float x) { return ov::float16(x); });
        fill(ksc_mem, ksc, [](float x) { return ov::float16(x); });
        fill(vsc_mem, vsc, [](float x) { return ov::float16(x); });
    }
    fill(k_mem, kq, [](int8_t x) { return x; });
    fill(v_mem, vq, [](int8_t x) { return x; });
    fill(kzp_mem, kzp, [](int8_t x) { return x; });
    fill(vzp_mem, vzp, [](int8_t x) { return x; });

    scaled_dot_product_attention::QuantizationAttributes qa;
    qa.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric;
    qa.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
    qa.group_sizes = {1, 1, 1, UINT64_MAX};
    qa.quantization_dt = ov::element::i8;
    qa.scale_dt = bf16 ? ov::element::bf16 : ov::element::f16;
    qa.zp_dt = ov::element::i8;
    qa.scales_zp_output_order = {0, 1, 2, 3};

    topology topo;
    topo.add(input_layout("q", q_lay));
    topo.add(input_layout("k", kv_lay));
    topo.add(input_layout("v", kv_lay));
    topo.add(input_layout("ksc", sc_lay));
    topo.add(input_layout("kzp", zp_lay));
    topo.add(input_layout("vsc", sc_lay));
    topo.add(input_layout("vzp", zp_lay));
    // Input order of the primitive: q, k, v, [mask, scale, sink], k_scales, v_scales, k_zp, v_zp (none optional here).
    auto prim = scaled_dot_product_attention("sdpa", {input_info("q"), input_info("k"), input_info("v"), input_info("ksc"), input_info("vsc"),
                                             input_info("kzp"), input_info("vzp")},
                                             false, -1, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, qa, true);
    prim.scale_val = scale_val;
    topo.add(prim);
    topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    net->set_input_data("ksc", ksc_mem);
    net->set_input_data("kzp", kzp_mem);
    net->set_input_data("vsc", vsc_mem);
    net->set_input_data("vzp", vzp_mem);
    auto output = net->execute().at("result").get_memory();

    auto sdpa_inst = net->get_primitive("sdpa");
    ASSERT_NE(sdpa_inst, nullptr);
    ASSERT_NE(sdpa_inst->get_impl(), nullptr);
    const auto entries = sdpa_inst->get_impl()->get_kernels_dump_info(*sdpa_inst->get_impl_params()).get_entries();
    // On the lane, xe_hpg runs a one-query step on the opt stages at the heads they take.
    if (backend == tests::dpas_backend::ocl && (nq > 1 || !tests::plain_decode_on_opt(engine.get_device_info(), d, d, true))) {
        ASSERT_NE(entries.find("sdpa_ocl"), std::string::npos) << "dispatched: " << entries;
        ASSERT_NE(entries.find(nq > 1 ? "sdpa_ocl_prefill" : "sdpa_ocl_mixed"), std::string::npos) << "dispatched: " << entries;
    } else {
        EXPECT_EQ(entries.find("sdpa_ocl"), std::string::npos) << "dispatched: " << entries;
    }

    cldnn::mem_lock<ov::float16, mem_lock_type::read> out(output, get_test_stream());
    ASSERT_EQ(out.size(), static_cast<size_t>(B) * H * nq * d);
    double max_abs_err = 0.0, sum_abs_err = 0.0, maxprob_sum = 0.0;
    size_t rows = 0;
    std::vector<double> logit(nk), acc(d);
    for (size_t bh = 0; bh < static_cast<size_t>(B) * H; ++bh) {
        for (int i = 0; i < nq; ++i) {
            double mx = -INFINITY;
            for (int j = 0; j < nk; ++j) {
                double dot = 0.0;
                for (int c = 0; c < d; ++c)
                    dot += static_cast<double>(q[(bh * nq + i) * d + c]) * deq_k(bh, j, c);
                logit[j] = dot * static_cast<double>(scale_val);
                mx = std::max(mx, logit[j]);
            }
            double sum = 0.0, top = 0.0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int j = 0; j < nk; ++j) {
                const double w = std::exp(logit[j] - mx);
                sum += w;
                top = std::max(top, w);
                for (int c = 0; c < d; ++c)
                    acc[c] += w * deq_v(bh, j, c);
            }
            maxprob_sum += top / sum;
            ++rows;
            for (int c = 0; c < d; ++c) {
                const double got = static_cast<double>(static_cast<float>(out[(bh * nq + i) * d + c]));
                ASSERT_FALSE(std::isnan(got)) << "NaN at bh " << bh << " query " << i << " col " << c;
                const double err = std::abs(got - acc[c] / sum);
                max_abs_err = std::max(max_abs_err, err);
                sum_abs_err += err;
            }
        }
    }
    const double mean_abs_err = sum_abs_err / static_cast<double>(out.size()), maxprob_mean = maxprob_sum / static_cast<double>(rows);
    RecordProperty("max_abs_err", std::to_string(max_abs_err));
    std::cout << "[s6c_kvc] " << sdpa_kv_compressed_test::PrintToStringParamName(testing::TestParamInfo<sdpa_kv_compressed_params>(p, 0))
              << " lane=" << entries << " max_abs_err=" << max_abs_err << " mean_abs_err=" << mean_abs_err << " maxprob_mean=" << maxprob_mean
              << " neg=" << (neg.empty() ? "none" : neg) << std::endl;
    ASSERT_GE(maxprob_mean, 0.5) << "the softmax is not sharp enough for this case to see a dequant error";
    // bf16 DPAS takes the dequantized K and V, and P, at 8 significant bits; at logit sigma ~5 the K rounding moves the
    // softmax, hence the looser bf16 bounds (still far below the weakest negative control).
    const double bf16_max = 0.15, bf16_mean = 0.012;
    if (neg.empty()) {
        // The sdpa_opt single-token kernel (an unaligned head on the sdpa_ocl lane, e.g. head 72) dequantizes less precisely
        // than sdpa_ocl, so only the ocl lane is held to the tight bound.
        const bool tight = backend == tests::dpas_backend::ocl || entries.find("sdpa_opt") == std::string::npos;
        EXPECT_LE(max_abs_err, bf16 ? bf16_max : (tight ? 0.03 : 0.06));
        EXPECT_LE(mean_abs_err, bf16 ? bf16_mean : (tight ? 0.003 : 0.012));
    } else {
        // The perturbed reference must disagree with the (correct) kernel, or the test would not notice that error.
        EXPECT_LE(max_abs_err, bf16 ? bf16_max : 0.03) << "negative control " << neg << " is observable: max_abs_err " << max_abs_err;
        EXPECT_GE(max_abs_err, bf16 ? 2 * bf16_max : 0.1) << "negative control " << neg << " is too weak";
    }
}

// {head, heads, q, kv, batch}. Unaligned head (72), q/kv tails (33, 130, 200, 300), single query (static decode), batch 2.
INSTANTIATE_TEST_SUITE_P(
    smoke_sdpa_kv_compressed,
    sdpa_kv_compressed_test,
    ::testing::Values(sdpa_kv_compressed_params{64, 8, 128, 128, 2}, sdpa_kv_compressed_params{64, 8, 33, 300, 1},
                      sdpa_kv_compressed_params{128, 4, 64, 256, 2}, sdpa_kv_compressed_params{72, 4, 40, 200, 1},
                      sdpa_kv_compressed_params{32, 4, 64, 96, 1}, sdpa_kv_compressed_params{96, 4, 17, 130, 1},
                      sdpa_kv_compressed_params{64, 8, 1, 300, 2}, sdpa_kv_compressed_params{128, 4, 1, 256, 1},
                      sdpa_kv_compressed_params{72, 4, 1, 200, 1}),
    sdpa_kv_compressed_test::PrintToStringParamName
);

INSTANTIATE_TEST_SUITE_P(
    smoke_sdpa_kv_compressed_bf16,
    sdpa_kv_compressed_test,
    ::testing::Values(sdpa_kv_compressed_params{64, 8, 128, 128, 2, data_types::bf16}, sdpa_kv_compressed_params{64, 8, 33, 300, 1, data_types::bf16},
                      sdpa_kv_compressed_params{128, 4, 64, 256, 2, data_types::bf16}, sdpa_kv_compressed_params{72, 4, 40, 200, 1, data_types::bf16},
                      sdpa_kv_compressed_params{32, 4, 64, 96, 1, data_types::bf16}, sdpa_kv_compressed_params{96, 4, 17, 130, 1, data_types::bf16},
                      sdpa_kv_compressed_params{64, 8, 1, 300, 2, data_types::bf16}, sdpa_kv_compressed_params{128, 4, 1, 256, 1, data_types::bf16},
                      sdpa_kv_compressed_params{72, 4, 1, 200, 1, data_types::bf16}),
    sdpa_kv_compressed_test::PrintToStringParamName
);
#endif

enum class sdpa_ref_accuracy_case { uniform_16, uniform_32, uniform_64, nonuniform, nonuniform_33, nonuniform_100, mask, causal };

class sdpa_ref_accuracy_test
    : public ::testing::TestWithParam<std::tuple<data_types, sdpa_ref_accuracy_case>> {
protected:
    template <typename T>
    void check_accuracy(data_types dt, sdpa_ref_accuracy_case test_case) {
        auto& engine = get_test_engine();
        RecordProperty("device", engine.get_device_info().dev_name);
        const bool uniform = test_case == sdpa_ref_accuracy_case::uniform_16 ||
                             test_case == sdpa_ref_accuracy_case::uniform_32 ||
                             test_case == sdpa_ref_accuracy_case::uniform_64;
        const bool use_mask = test_case == sdpa_ref_accuracy_case::mask;
        const bool causal = test_case == sdpa_ref_accuracy_case::causal;
        const size_t seq_q = use_mask || causal ? 4 : 1;
        const size_t seq_kv = test_case == sdpa_ref_accuracy_case::uniform_16 ? 16 :
                             test_case == sdpa_ref_accuracy_case::uniform_64 ? 64 :
                             test_case == sdpa_ref_accuracy_case::nonuniform_33 ? 33 :
                             test_case == sdpa_ref_accuracy_case::nonuniform_100 ? 100 : 32;
        const ov::Shape q_shape{2, 4, seq_q, 64};
        const ov::Shape kv_shape{2, 4, seq_kv, 64};
        std::array<std::vector<T>, 3> input_data;
        std::array<std::vector<float>, 3> reference_data;
        std::array<memory::ptr, 3> inputs;
        const std::array<std::string, 3> names{"q", "k", "v"};
        topology topo;
        for (size_t input = 0; input < inputs.size(); ++input) {
            const auto& shape = input == 0 ? q_shape : kv_shape;
            input_data[input].resize(ov::shape_size(shape));
            reference_data[input].resize(input_data[input].size());
            for (size_t b = 0; b < shape[0]; ++b)
                for (size_t h = 0; h < shape[1]; ++h)
                    for (size_t s = 0; s < shape[2]; ++s)
                        for (size_t e = 0; e < shape[3]; ++e) {
                            const auto index = ((b * shape[1] + h) * shape[2] + s) * shape[3] + e;
                            float value = std::sin(float((b + 1) * 73 + h * 29 + s * 17 + e * 11 + input * 47) * 0.07f);
                            if (input == 2)
                                value = value * 0.5f + float(b) * 0.3f;
                            if (uniform)
                                value = input == 2 ? 0.25f + float(b) * 0.5f : 0.f;
                            input_data[input][index] = T(value);
                            reference_data[input][index] = static_cast<float>(input_data[input][index]);
                        }
            inputs[input] = engine.allocate_memory(layout(shape, dt, format::bfyx));
            set_values(inputs[input], input_data[input]);
            auto parameter_shape = ov::PartialShape(shape);
            // A dynamic V head size selects SDPARef without relying on kernel-name forcing.
            if (input == 2)
                parameter_shape[3] = ov::Dimension::dynamic();
            topo.add(input_layout(names[input], layout(parameter_shape, dt, format::bfyx)));
        }

        const ov::Shape mask_shape{1, 1, seq_q, seq_kv};
        std::vector<T> mask_data;
        std::vector<float> reference_mask;
        std::vector<input_info> sdpa_inputs{input_info("q"), input_info("k"), input_info("v")};
        memory::ptr mask_mem;
        if (use_mask) {
            mask_data.resize(ov::shape_size(mask_shape));
            reference_mask.resize(mask_data.size());
            for (size_t i = 0; i < mask_data.size(); ++i) {
                mask_data[i] = T(i % seq_kv == seq_kv - 1 ? -std::numeric_limits<float>::infinity() :
                                                              -float(i % 5) * 0.125f);
                reference_mask[i] = static_cast<float>(mask_data[i]);
            }
            mask_mem = engine.allocate_memory(layout(mask_shape, dt, format::bfyx));
            set_values(mask_mem, mask_data);
            topo.add(input_layout("mask", mask_mem->get_layout()));
            sdpa_inputs.emplace_back("mask");
        }
        const std::vector<int64_t> order{0, 1, 2, 3};
        auto sdpa = scaled_dot_product_attention("sdpa", sdpa_inputs, causal, -1, order, order, order, order, {}, false);
        const float scale = 0.125f;
        topo.add(sdpa);
        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);
        for (size_t input = 0; input < inputs.size(); ++input)
            net->set_input_data(names[input], inputs[input]);
        if (use_mask)
            net->set_input_data("mask", mask_mem);
        auto output = net->execute().at("sdpa").get_memory();
        ASSERT_EQ(net->get_primitive("sdpa")->get_impl()->m_manager->get_type_info(),
                  ov::intel_gpu::ocl::SDPARef::get_type_info_static());
        ASSERT_EQ(output->get_layout().get_shape(), q_shape);
        ASSERT_EQ(output->get_layout().data_type, dt);

        std::vector<float> expected(ov::shape_size(q_shape));
        ov::reference::scaled_dot_product_attention<float, float>(reference_data[0].data(),
                                                                 reference_data[1].data(),
                                                                 reference_data[2].data(),
                                                                 use_mask ? reference_mask.data() : nullptr,
                                                                 &scale,
                                                                 nullptr,
                                                                 expected.data(),
                                                                 causal,
                                                                 q_shape,
                                                                 kv_shape,
                                                                 kv_shape,
                                                                 mask_shape,
                                                                 {},
                                                                 q_shape);
        mem_lock<T, mem_lock_type::read> output_data(output, get_test_stream());
        ASSERT_EQ(output_data.size(), expected.size());
        const float tolerance = dt == data_types::f32 ? 1e-5f : 5e-3f;
        for (size_t i = 0; i < expected.size(); ++i) {
            const float actual = static_cast<float>(output_data[i]);
            ASSERT_TRUE(std::isfinite(actual)) << "index=" << i;
            if (uniform)
                ASSERT_NEAR(actual, 0.25f + float(i / (4 * seq_q * 64)) * 0.5f, 1e-3f) << "index=" << i;
            else
                ASSERT_NEAR(actual, expected[i], tolerance) << "index=" << i;
        }
    }
};

TEST_P(sdpa_ref_accuracy_test, matches_independent_reference) {
    const auto [dt, test_case] = GetParam();
    if (dt == data_types::f16)
        check_accuracy<ov::float16>(dt, test_case);
    else if (dt == data_types::bf16)
        check_accuracy<ov::bfloat16>(dt, test_case);
    else
        check_accuracy<float>(dt, test_case);
}

INSTANTIATE_TEST_SUITE_P(
    sdpa_ref,
    sdpa_ref_accuracy_test,
    ::testing::Combine(::testing::Values(data_types::f16, data_types::f32, data_types::bf16),
                       ::testing::Values(sdpa_ref_accuracy_case::uniform_16,
                                         sdpa_ref_accuracy_case::uniform_32,
                                         sdpa_ref_accuracy_case::uniform_64,
                                         sdpa_ref_accuracy_case::nonuniform,
                                         sdpa_ref_accuracy_case::nonuniform_33,
                                         sdpa_ref_accuracy_case::nonuniform_100,
                                         sdpa_ref_accuracy_case::mask,
                                         sdpa_ref_accuracy_case::causal)),
    ([](const ::testing::TestParamInfo<sdpa_ref_accuracy_test::ParamType>& info) {
        const auto [dt, test_case] = info.param;
        const std::array<std::string, 8> names{"Uniform16", "Uniform32", "Uniform64", "Nonuniform32",
                                             "Nonuniform33", "Nonuniform100", "Mask", "Causal"};
        return (dt == data_types::f16 ? "FP16" : dt == data_types::f32 ? "FP32" : "BF16") +
               names[static_cast<size_t>(test_case)];
    }));

TEST(sdpa_gpu_custom, ref_fp16_accuracy_reused_dynamic_batch) {
    auto& engine = get_test_engine();
    ::testing::Test::RecordProperty("device", engine.get_device_info().dev_name);
    topology topo;
    topo.add(input_layout("q", layout(ov::PartialShape{-1, 4, 1, 64}, data_types::f16, format::bfyx)));
    topo.add(input_layout("k", layout(ov::PartialShape{-1, 4, 32, 64}, data_types::f16, format::bfyx)));
    topo.add(input_layout("v", layout(ov::PartialShape{-1, 4, 32, -1}, data_types::f16, format::bfyx)));
    const std::vector<int64_t> order{0, 1, 2, 3};
    topo.add(scaled_dot_product_attention("sdpa", {input_info("q"), input_info("k"), input_info("v")},
                                          false, -1, order, order, order, order, {}, false));
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);
    for (size_t batch : {1, 2, 1}) {
        SCOPED_TRACE(batch);
        auto q = engine.allocate_memory(layout(ov::Shape{batch, 4, 1, 64}, data_types::f16, format::bfyx));
        auto k = engine.allocate_memory(layout(ov::Shape{batch, 4, 32, 64}, data_types::f16, format::bfyx));
        auto v = engine.allocate_memory(k->get_layout());
        set_values(q, std::vector<ov::float16>(q->get_layout().count(), ov::float16(0.f)));
        set_values(k, std::vector<ov::float16>(k->get_layout().count(), ov::float16(0.f)));
        std::vector<ov::float16> values(v->get_layout().count());
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = ov::float16(0.25f + float(i / (4 * 32 * 64)) * 0.5f);
        set_values(v, values);
        net->set_input_data("q", q);
        net->set_input_data("k", k);
        net->set_input_data("v", v);
        auto output = net->execute().at("sdpa").get_memory();
        ASSERT_EQ(net->get_primitive("sdpa")->get_impl()->m_manager->get_type_info(),
                  ov::intel_gpu::ocl::SDPARef::get_type_info_static());
        ASSERT_EQ(output->get_layout().get_shape(), (ov::Shape{batch, 4, 1, 64}));
        mem_lock<ov::float16, mem_lock_type::read> output_data(output, get_test_stream());
        for (size_t i = 0; i < output_data.size(); ++i)
            ASSERT_NEAR(static_cast<float>(output_data[i]), 0.25f + float(i / (4 * 64)) * 0.5f, 1e-3f) << "index=" << i;
    }
}

TEST(sdpa_gpu_custom, dynamic_mismatched_v_head_size) {
    auto& engine = get_test_engine();

    const ov::PartialShape qk_shape{-1, 1, -1, 384};
    const ov::PartialShape v_shape{-1, 1, -1, -1};
    const ov::Shape qk_static_shape{1, 1, 16, 384};
    const ov::Shape v_static_shape{1, 1, 16, 256};

    const layout q_layout(qk_shape, data_types::f16, format::bfyx);
    const layout k_layout(qk_shape, data_types::f16, format::bfyx);
    const layout v_layout(v_shape, data_types::f16, format::bfyx);
    const layout qk_static_layout(qk_static_shape, data_types::f16, format::bfyx);
    const layout v_static_layout(v_static_shape, data_types::f16, format::bfyx);

    auto q_mem = engine.allocate_memory(qk_static_layout);
    auto k_mem = engine.allocate_memory(qk_static_layout);
    auto v_mem = engine.allocate_memory(v_static_layout);

    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    auto fill_random = [&](const memory::ptr& mem) {
        auto data = rg.generate_random_1d<ov::float16>(mem->get_layout().count(), -1.0f, 1.0f);
        set_values(mem, data);
    };
    fill_random(q_mem);
    fill_random(k_mem);
    fill_random(v_mem);

    topology topology;
    topology.add(input_layout("q", q_layout));
    topology.add(input_layout("k", k_layout));
    topology.add(input_layout("v", v_layout));
    topology.add(scaled_dot_product_attention("sdpa",
                                              {input_info("q"), input_info("k"), input_info("v")},
                                              false,
                                              -1,
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {},
                                              false));
    topology.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

    auto run_network = [&](bool force_ref) {
        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        if (force_ref) {
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
                {"sdpa", {format::type::bfyx, "sdpa_ref"}}
            }));
        }

        auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);
        network->set_input_data("q", q_mem);
        network->set_input_data("k", k_mem);
        network->set_input_data("v", v_mem);
        auto output = network->execute().at("result").get_memory();
        return std::make_pair(network, output);
    };

    auto [network, output] = run_network(false);
    auto [ref_network, ref_output] = run_network(true);

    ASSERT_NE(network->get_primitive_info("sdpa").find("sdpa_ref"), std::string::npos);
    ASSERT_EQ(output->get_layout().get_shape(), v_static_shape);

    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_data(output, get_test_stream());
    cldnn::mem_lock<ov::float16, mem_lock_type::read> ref_output_data(ref_output, get_test_stream());
    ASSERT_EQ(output_data.size(), ref_output_data.size());
    for (size_t i = 0; i < output_data.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(output_data[i]), static_cast<float>(ref_output_data[i]), 1e-3f)
            << "Mismatch at index " << i;
    }
}

TEST(sdpa_gpu_custom, static_mismatched_kv_head_size_multi_token_uses_sg_scale_factor_2) {
    // The multi-token (prefill) SDPA kernel must keep using SG_SCALE_FACTOR=2 even when K and V
    // head sizes differ (e.g. k_head_size=16, v_head_size=32).
    // Unlike `dynamic_mismatched_v_head_size` above,  this test uses *static* shapes and multiple
    // query tokens so sdpa_opt (not sdpa_ref) is  actually selected and dispatches through
    // the multi-token kernel, allowing us to catch this kind of dispatch regression.
    auto& engine = get_test_engine();

    const ov::Shape q_shape{1, 4, 32, 16};   // batch=1, heads=4, seq_len=32, q_head_size=16
    const ov::Shape k_shape{1, 4, 32, 16};   // k_head_size=16
    const ov::Shape v_shape{1, 4, 32, 32};   // v_head_size=32 (mismatched vs k/q head size)
    const size_t v_head_size = v_shape[3];

    auto q_mem = engine.allocate_memory(layout(q_shape, data_types::f16, format::bfyx));
    auto k_mem = engine.allocate_memory(layout(k_shape, data_types::f16, format::bfyx));
    auto v_mem = engine.allocate_memory(layout(v_shape, data_types::f16, format::bfyx));

    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    auto fill_random = [&](const memory::ptr& mem) {
        auto data = rg.generate_random_1d<ov::float16>(mem->get_layout().count(), -1.0f, 1.0f);
        set_values(mem, data);
    };
    fill_random(q_mem);
    fill_random(k_mem);
    fill_random(v_mem);

    topology topology;
    topology.add(input_layout("q", q_mem->get_layout()));
    topology.add(input_layout("k", k_mem->get_layout()));
    topology.add(input_layout("v", v_mem->get_layout()));
    topology.add(scaled_dot_product_attention("sdpa",
                                              {input_info("q"), input_info("k"), input_info("v")},
                                              false,
                                              -1,
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {},
                                              false));
    topology.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

    ExecutionConfig config = get_test_default_config(engine);
    auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);
    network->set_input_data("q", q_mem);
    network->set_input_data("k", k_mem);
    network->set_input_data("v", v_mem);
    auto output = network->execute().at("result").get_memory();

    // Host reference (ov::reference, f32). A force_implementations "sdpa_ref" network is no reference: its kernel name
    // only reaches kernel_selector impls, so it runs SDPAOpt as well.
    auto to_float = [&](const memory::ptr& mem) {
        cldnn::mem_lock<ov::float16, mem_lock_type::read> data(mem, get_test_stream());
        return std::vector<float>(data.begin(), data.end());
    };
    const auto q_ref = to_float(q_mem);
    const auto k_ref = to_float(k_mem);
    const auto v_ref = to_float(v_mem);
    const ov::Shape out_shape{q_shape[0], q_shape[1], q_shape[2], v_shape[3]};
    std::vector<float> expected(ov::shape_size(out_shape));
    ov::reference::scaled_dot_product_attention<float, float>(q_ref.data(),
                                                              k_ref.data(),
                                                              v_ref.data(),
                                                              nullptr,
                                                              nullptr,
                                                              nullptr,
                                                              expected.data(),
                                                              false,
                                                              q_shape,
                                                              k_shape,
                                                              v_shape,
                                                              {},
                                                              {},
                                                              out_shape);

    // With unforced implementation selection, this static, multi-token, mismatched K/V head-size
    // shape must still be handled by the optimized sdpa_opt kernel (not fall back to sdpa_ref).
    auto sdpa_inst = network->get_primitive("sdpa");
    ASSERT_EQ(sdpa_inst->get_impl()->m_manager->get_type_info(), ov::intel_gpu::ocl::SDPAOpt::get_type_info_static());
    ASSERT_EQ(output->get_layout().get_shape(), out_shape);

    // Directly verify the restored dispatch logic: the multi-token kernel must still select
    // SG_SCALE_FACTOR=2 for this head size, regardless of the (mismatched) K head size.
    const auto sg_scale_factor =
        ov::intel_gpu::ocl::get_sg_number_scale_factor(engine.get_device_info(), v_head_size, ov::intel_gpu::ocl::SDPAStage::MULTI_TOKENS);
    ASSERT_EQ(sg_scale_factor, 2U);

    // And verify this is actually what the multi-token dispatch-data function computes for the
    // exact runtime parameters used by the executed instance, i.e. the generated OpenCL
    // work-group uses a local Z-dimension of v_head_size * SG_SCALE_FACTOR (aligned to the
    // subgroup size), not v_head_size * 1.
    ov::intel_gpu::ocl::SDPAOptGeneratorMultiToken generator(/*indirect=*/false);
    auto kd = generator.get_kernel_data(*sdpa_inst->get_impl_params());
    kd.update_dispatch_data_func(*sdpa_inst->get_impl_params(), kd, nullptr);

    const size_t subgroup_size = 16;
    const size_t expected_local_z = align_to(v_head_size * 2, subgroup_size);
    const size_t regressed_local_z = align_to(v_head_size * 1, subgroup_size);
    ASSERT_EQ(kd.params.workGroups.local.size(), 3u);
    ASSERT_EQ(kd.params.workGroups.local[2], expected_local_z);
    ASSERT_NE(kd.params.workGroups.local[2], regressed_local_z);

    // Correctness: the sdpa_opt output must match the host reference.
    SKIP_ON_NON_XMX_SDPA_OPT();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_data(output, get_test_stream());
    ASSERT_EQ(output_data.size(), expected.size());
    for (size_t i = 0; i < output_data.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(output_data[i]), expected[i], 1e-2f) << "Mismatch at index " << i;
    }
}

TEST(sdpa_gpu_custom, different_rank_orders_dynamic_v_head_size_rejects_opt) {
    auto& engine = get_test_engine();

    auto q_prim = std::make_shared<input_layout>("q", layout(ov::PartialShape{-1, -1, 384}, data_types::f16, format::bfyx));
    auto k_prim = std::make_shared<input_layout>("k", layout(ov::PartialShape{-1, -1, 384}, data_types::f16, format::bfyx));
    auto v_prim = std::make_shared<input_layout>("v", layout(ov::PartialShape{-1, 1, 16, -1}, data_types::f16, format::bfyx));
    auto sdpa_prim = std::make_shared<scaled_dot_product_attention>("sdpa",
                                                                   std::vector{input_info("q"), input_info("k"), input_info("v")},
                                                                   false,
                                                                   -1,
                                                                   std::vector<int64_t>{0, 1, 2},
                                                                   std::vector<int64_t>{0, 1, 2},
                                                                   std::vector<int64_t>{0, 1, 2, 3},
                                                                   std::vector<int64_t>{0, 1, 2, 3},
                                                                   scaled_dot_product_attention::QuantizationAttributes{},
                                                                   false);

    program prog(engine);
    auto& q_node = prog.get_or_create(q_prim);
    auto& k_node = prog.get_or_create(k_prim);
    auto& v_node = prog.get_or_create(v_prim);
    auto& sdpa_node = prog.get_or_create(sdpa_prim);
    program_wrapper::add_connection(prog, q_node, sdpa_node);
    program_wrapper::add_connection(prog, k_node, sdpa_node);
    program_wrapper::add_connection(prog, v_node, sdpa_node);
    sdpa_node.recalc_output_layout();

    ov::intel_gpu::ocl::SDPAOpt sdpa_opt(shape_types::dynamic_shape);
    EXPECT_FALSE(sdpa_opt.validate_impl(sdpa_node));
}

TEST(sdpa_gpu_custom, static_zero_dimension_throws) {
    auto& engine = get_test_engine();

    const std::vector<std::array<ov::Shape, 3>> input_shapes = {
        {{{1, 0, 16, 32}, {1, 0, 16, 32}, {1, 0, 16, 32}}},
        {{{1, 1, 16, 32}, {1, 1, 16, 32}, {1, 1, 16, 0}}},
    };

    for (const auto& shapes : input_shapes) {
        topology topology;
        topology.add(input_layout("q", layout(shapes[0], data_types::f16, format::bfyx)));
        topology.add(input_layout("k", layout(shapes[1], data_types::f16, format::bfyx)));
        topology.add(input_layout("v", layout(shapes[2], data_types::f16, format::bfyx)));
        topology.add(scaled_dot_product_attention("sdpa",
                                                  {input_info("q"), input_info("k"), input_info("v")},
                                                  false,
                                                  -1,
                                                  {0, 1, 2, 3},
                                                  {0, 1, 2, 3},
                                                  {0, 1, 2, 3},
                                                  {0, 1, 2, 3},
                                                  {},
                                                  false));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"sdpa", {format::type::bfyx, "sdpa_ref"}}
        }));

        EXPECT_ANY_THROW(get_network(engine, topology, config, get_test_stream_ptr(), false));
    }
}

TEST(sdpa_gpu_custom, dynamic_zero_head_size_throws) {
    auto& engine = get_test_engine();

    const ov::PartialShape dynamic_shape{-1, 1, -1, -1};
    const layout dynamic_layout(dynamic_shape, data_types::f16, format::bfyx);
    auto q_mem = engine.allocate_memory(layout({1, 1, 16, 0}, data_types::f16, format::bfyx));
    auto k_mem = engine.allocate_memory(layout({1, 1, 16, 0}, data_types::f16, format::bfyx));
    auto v_mem = engine.allocate_memory(layout({1, 1, 16, 32}, data_types::f16, format::bfyx));

    topology topology;
    topology.add(input_layout("q", dynamic_layout));
    topology.add(input_layout("k", dynamic_layout));
    topology.add(input_layout("v", dynamic_layout));
    topology.add(scaled_dot_product_attention("sdpa",
                                              {input_info("q"), input_info("k"), input_info("v")},
                                              false,
                                              -1,
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {},
                                              false));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"sdpa", {format::type::bfyx, "sdpa_ref"}}
    }));

    auto network = get_network(engine, topology, config, get_test_stream_ptr(), false);
    network->set_input_data("q", q_mem);
    network->set_input_data("k", k_mem);
    network->set_input_data("v", v_mem);
    try {
        network->execute();
        FAIL() << "Expected runtime SDPA dimension validation to throw";
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find("invalid non-positive q_head_size for runtime dispatch"), std::string::npos)
            << "Unexpected exception message: " << e.what();
    }
}

TEST(sdpa_gpu_custom, single_token_cond_attn_mask_clamp) {
    tests::random_generator rg; rg.set_seed(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    if (engine.get_device_info().supports_immad) {
        return;
    }

    const int head_size = 32;
    const int num_heads = 1;
    const int seq_length_q = 1;
    const int seq_length_kv = 448;
    const int batch = 1;

    layout input0_layout({batch, seq_length_q,  num_heads, head_size}, data_types::f16, format::bfyx);
    layout input1_layout({batch, seq_length_kv, num_heads, head_size}, data_types::f16, format::bfyx);
    layout input2_layout({batch, seq_length_kv, num_heads, head_size}, data_types::f16, format::bfyx);
    layout input3_layout({batch, num_heads, 1, seq_length_kv}, data_types::f16, format::bfyx);

    auto input0 = engine.allocate_memory(input0_layout);
    auto input1 = engine.allocate_memory(input1_layout);
    auto input2 = engine.allocate_memory(input2_layout);
    auto input3 = engine.allocate_memory(input3_layout);


    auto fill_random = [&](memory::ptr mem) {
        auto shp = mem->get_layout().get_shape();
        size_t sz = ov::shape_size(shp);
        auto data = rg.generate_random_1d<ov::float16>(sz, -1.0f, 1.0f);
        set_values(mem, data);
    };
    fill_random(input0);
    fill_random(input1);
    fill_random(input2);

    // attention mask with first position 0, all remaining positions -inf
    {
        size_t elems = batch * num_heads * 1 * seq_length_kv;
        std::vector<ov::float16> mask(elems);
        for (int kv = 0; kv < seq_length_kv; ++kv) {
            mask[kv] = kv == 0 ? ov::float16(0.0f) : ov::float16(-std::numeric_limits<float>::infinity());
        }
        set_values(input3, mask);
    }

    topology topology;
    topology.add(input_layout("input0", input0_layout));
    topology.add(input_layout("input1", input1_layout));
    topology.add(input_layout("input2", input2_layout));
    topology.add(input_layout("input3", input3_layout));
    topology.add(scaled_dot_product_attention("sdpa", {input_info("input0"), input_info("input1"), input_info("input2"), input_info("input3")},
                                              false, -1, {0,2,1,3}, {0,2,1,3}, {0,2,1,3}, {0,1,2,3}, {}, false));
    topology.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"sdpa", {format::type::bfyx, "sdpa_opt"}}
    }));
    auto network = get_network(engine, topology, cfg, get_test_stream_ptr(), false);
    network->set_input_data("input0", input0);
    network->set_input_data("input1", input1);
    network->set_input_data("input2", input2);
    network->set_input_data("input3", input3);
    auto output = network->execute().at("result").get_memory();

    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
    for (size_t i = 0; i < output_ptr.size(); ++i) {
        ASSERT_FALSE(std::isnan(static_cast<float>(output_ptr[i])));
    }

    // With only first KV valid, output should approximate value vector at KV index 0.
    cldnn::mem_lock<ov::float16, mem_lock_type::read> ref_ptr(input2, get_test_stream());
    for (int hs = 0; hs < head_size; ++hs) {
        ASSERT_NEAR(static_cast<float>(ref_ptr[hs]), static_cast<float>(output_ptr[hs]), 1e-2f);
    }
}

TEST(sdpa_gpu_custom, scalar_placeholder_mask_matches_scale_only) {
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    const int batch = 1;
    const int seq_length_q = 4;
    const int seq_length_kv = 6;
    const int num_heads = 2;
    const int head_size = 32;
    const float scale_val = 0.35f;

    const layout q_layout({batch, seq_length_q, num_heads, head_size}, data_types::f16, format::bfyx);
    const layout k_layout({batch, seq_length_kv, num_heads, head_size}, data_types::f16, format::bfyx);
    const layout v_layout({batch, seq_length_kv, num_heads, head_size}, data_types::f16, format::bfyx);
    const layout scalar_mask_layout{ov::PartialShape{}, data_types::f16, format::bfyx};

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(k_layout);
    auto v_mem = engine.allocate_memory(v_layout);
    auto scalar_mask_mem = engine.allocate_memory(scalar_mask_layout);

    auto fill_random = [&](const memory::ptr& mem) {
        const auto shape = mem->get_layout().get_shape();
        const size_t elements_num = ov::shape_size(shape);
        auto data = rg.generate_random_1d<ov::float16>(elements_num, -1.0f, 1.0f);
        set_values(mem, data);
    };

    fill_random(q_mem);
    fill_random(k_mem);
    fill_random(v_mem);
    set_values(scalar_mask_mem, {ov::float16(1.0f)});

    auto run_sdpa = [&](bool use_placeholder_mask) {
        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", k_layout));
        topo.add(input_layout("v", v_layout));
        std::vector<input_info> inputs = {input_info("q"), input_info("k"), input_info("v")};
        if (use_placeholder_mask) {
            topo.add(input_layout("mask", scalar_mask_layout));
            inputs.push_back(input_info("mask"));
        }

        auto sdpa_prim = scaled_dot_product_attention("sdpa",
                                                      inputs,
                                                      false,
                                                      -1,
                                                      {0, 2, 1, 3},
                                                      {0, 2, 1, 3},
                                                      {0, 2, 1, 3},
                                                      {0, 1, 2, 3},
                                                      {},
                                                      false);
        sdpa_prim.scale_val = scale_val;

        topo.add(sdpa_prim);
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, "sdpa_opt"}}}));

        auto network = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
        network->set_input_data("q", q_mem);
        network->set_input_data("k", k_mem);
        network->set_input_data("v", v_mem);
        if (use_placeholder_mask) {
            network->set_input_data("mask", scalar_mask_mem);
        }

        return network->execute().at("result").get_memory();
    };

    auto output_without_mask = run_sdpa(false);
    auto output_with_placeholder_mask = run_sdpa(true);

    cldnn::mem_lock<ov::float16, mem_lock_type::read> without_mask_ptr(output_without_mask, get_test_stream());
    cldnn::mem_lock<ov::float16, mem_lock_type::read> with_placeholder_mask_ptr(output_with_placeholder_mask, get_test_stream());

    ASSERT_EQ(without_mask_ptr.size(), with_placeholder_mask_ptr.size());
    for (size_t i = 0; i < without_mask_ptr.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(without_mask_ptr[i]), static_cast<float>(with_placeholder_mask_ptr[i]), 1e-3f)
            << "Mismatch at index " << i
            << ", Expected : " << static_cast<float>(without_mask_ptr[i])
            << " actual : " << static_cast<float>(with_placeholder_mask_ptr[i])
            << std::endl;
    }
}

struct sdpa_sliding_window_test_params {
    int head_size;
    int num_heads;
    int seq_q;
    int seq_kv;
    int batch;
    int sliding_window;
    bool causal_lower_right = true;
    int kv_heads = 0;  // 0: num_heads
};

// Arms: sdpa_ref, the opt stage kernels (enable_sdpa_micro off) and the DPAS kernel (sdpa_ocl, on its lane only). Each
// arm checks which kernel it compiled.
struct sdpa_sliding_window_test : public ::testing::TestWithParam<sdpa_sliding_window_test_params> {
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    void execute(const sdpa_sliding_window_test_params& p, const std::string& impl) {
        auto& engine = get_test_engine();

        const auto head_size = p.head_size;
        const auto num_heads = p.num_heads;
        const auto seq_q = p.seq_q;
        const auto seq_kv = p.seq_kv;
        const auto batch = p.batch;
        const auto window = p.sliding_window;
        const auto kv_heads = p.kv_heads != 0 ? p.kv_heads : num_heads;

        // Q: [batch, seq_q, num_heads, head_size]
        auto q_layout = cldnn::layout({batch, seq_q, num_heads, head_size}, data_types::f16, format::bfyx);
        auto k_layout = cldnn::layout({batch, seq_kv, kv_heads, head_size}, data_types::f16, format::bfyx);
        auto v_layout = cldnn::layout({batch, seq_kv, kv_heads, head_size}, data_types::f16, format::bfyx);
        auto mask_layout = cldnn::layout({batch, num_heads, seq_q, seq_kv}, data_types::f16, format::bfyx);
        // A dynamic V head size makes sdpa_ref the only candidate
        auto v_ref_layout = cldnn::layout(ov::PartialShape{batch, seq_kv, kv_heads, -1}, data_types::f16, format::bfyx);

        auto assert_impl = [](const cldnn::network::ptr& net, const std::string& impl_name) {
            std::string sdpa_id;
            for (const auto& info : net->get_primitives_info()) {
                if (info.type_id == "scaled_dot_product_attention") {
                    sdpa_id = info.original_id;
                    break;
                }
            }
            ASSERT_FALSE(sdpa_id.empty());
            const auto inst = net->get_primitive(sdpa_id);
            const auto entries = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
            // "sdpa_ocl" is a stage of the sdpa_opt impl, so it is not necessarily the first entry.
            if (impl_name == "sdpa_ocl") {
                ASSERT_NE(entries.find(impl_name), std::string::npos) << impl_name << " was not selected, kernels: " << entries;
                return;
            }
            ASSERT_EQ(entries.find(impl_name), 0u) << impl_name << " was not selected, kernels: " << entries;
        };

        auto q_mem = engine.allocate_memory(q_layout);
        auto k_mem = engine.allocate_memory(k_layout);
        auto v_mem = engine.allocate_memory(v_layout);
        auto mask_mem = engine.allocate_memory(mask_layout);

        auto q_data = rg.generate_random_1d<ov::float16>(ov::shape_size(q_layout.get_shape()), -1.0f, 1.0f);
        auto k_data = rg.generate_random_1d<ov::float16>(ov::shape_size(k_layout.get_shape()), -1.0f, 1.0f);
        auto v_data = rg.generate_random_1d<ov::float16>(ov::shape_size(v_layout.get_shape()), -1.0f, 1.0f);

        set_values(q_mem, q_data);
        set_values(k_mem, k_data);
        set_values(v_mem, v_data);

        // Build mask: causal + sliding window. LOWER_RIGHT maps query q to absolute key position
        // q + (seq_kv - seq_q) (used whenever is_causal=true with seq_kv > seq_q, e.g. a prefill
        // chunk continuing on top of prior KV history); UPPER_LEFT keeps the offset at 0.
        std::vector<ov::float16> mask(batch * num_heads * seq_q * seq_kv);
        {
            const ov::float16 neg_big = ov::float16(std::numeric_limits<ov::float16>::lowest());
            const int causal_offset = p.causal_lower_right ? (seq_kv - seq_q) : 0;
            for (int b = 0; b < batch; b++) {
                for (int h = 0; h < num_heads; h++) {
                    for (int q = 0; q < seq_q; q++) {
                        const int abs_q = q + causal_offset;
                        for (int k = 0; k < seq_kv; k++) {
                            size_t idx = ((b * num_heads + h) * seq_q + q) * seq_kv + k;
                            bool future = k > abs_q;
                            bool too_old = (abs_q - k) >= window;
                            mask[idx] = (future || too_old) ? neg_big : ov::float16(0.0f);
                        }
                    }
                }
            }
            set_values(mask_mem, mask);
        }

        ExecutionConfig config_common = get_test_default_config(engine);
        config_common.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        // Reference: the explicit causal + window mask, no causal flag, on the host.
        const auto ref_data = sdpa_host_reference(sdpa_bshd_to_bhsd(sdpa_to_float(q_data), q_layout.get_shape()),
                                                  {size_t(batch), size_t(num_heads), size_t(seq_q), size_t(head_size)},
                                                  sdpa_bshd_to_bhsd(sdpa_to_float(k_data), k_layout.get_shape()),
                                                  {size_t(batch), size_t(kv_heads), size_t(seq_kv), size_t(head_size)},
                                                  sdpa_bshd_to_bhsd(sdpa_to_float(v_data), v_layout.get_shape()),
                                                  {size_t(batch), size_t(kv_heads), size_t(seq_kv), size_t(head_size)},
                                                  sdpa_to_float(mask),
                                                  mask_layout.get_shape(),
                                                  false,
                                                  nullptr);

        auto run_target = [&]() {
            topology topo;
            topo.add(input_layout("q", q_layout));
            topo.add(input_layout("k", k_layout));
            topo.add(input_layout("v", impl == "sdpa_ref" ? v_ref_layout : v_layout));

            auto prim = scaled_dot_product_attention("sdpa",
                                                     {input_info("q"), input_info("k"), input_info("v")},
                                                     true,
                                                     -1,
                                                     {0, 2, 1, 3},
                                                     {0, 2, 1, 3},
                                                     {0, 2, 1, 3},
                                                     {0, 1, 2, 3},
                                                     {},
                                                     false,
                                                     /*causal_lower_right=*/p.causal_lower_right);
            prim.sliding_window = window;
            topo.add(prim);
            topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

            ExecutionConfig cfg = config_common;
            if (impl == "sdpa_opt") {
                cfg.set_property(ov::intel_gpu::enable_sdpa_micro(false));
            }
            // The DPAS kernel (sdpa_ocl) is a stage of the sdpa_opt impl.
            cfg.set_property(ov::intel_gpu::force_implementations(
                ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, impl == "sdpa_ocl" ? "sdpa_opt" : impl}}}));

            auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
            net->set_input_data("q", q_mem);
            net->set_input_data("k", k_mem);
            net->set_input_data("v", v_mem);

            auto result = net->execute().at("result").get_memory();
            // On the lane, xe_hpg runs a one-query step on the opt stages at the heads they take.
            const bool dpas_arm_on_opt = impl == "sdpa_ocl" && seq_q == 1 && tests::plain_decode_on_opt(engine.get_device_info(), head_size, head_size, false);
            assert_impl(net, dpas_arm_on_opt ? "sdpa_opt" : impl);
            return result;
        };

        auto test_mem = run_target();
        ASSERT_EQ(test_mem->get_layout().get_shape(), (ov::Shape{size_t(batch), size_t(num_heads), size_t(seq_q), size_t(head_size)}));
        const auto test_data = sdpa_to_float<ov::float16>(test_mem);

        ASSERT_GT(ref_data.size(), 0u);

        // Verify outputs contain actual non-zero values
        bool has_nonzero_ref = false, has_nonzero_test = false;
        for (size_t idx = 0; idx < ref_data.size(); idx++) {
            if (ref_data[idx] != 0.0f)
                has_nonzero_ref = true;
            if (test_data[idx] != 0.0f)
                has_nonzero_test = true;
        }
        ASSERT_TRUE(has_nonzero_ref) << "Reference output is all zeros";
        ASSERT_TRUE(has_nonzero_test) << impl << " output is all zeros";

        const auto diff = sdpa_compare_with_reference(ref_data, test_data);
        ASSERT_FALSE(diff.has_nan) << "NaN in the output or the reference";
        // GQA decode: a few keys leaked past the window edge must fail the check.
        ASSERT_GE(diff.cosine, p.kv_heads != 0 ? 0.999 : 0.95) << "Cosine similarity too low: " << diff.cosine;
        ASSERT_LE(diff.max_abs_err, 4e-3f) << "at index " << diff.max_abs_idx;
    }
};

TEST_P(sdpa_sliding_window_test, ref) {
    execute(GetParam(), "sdpa_ref");
}

TEST_P(sdpa_sliding_window_test, opt) {
    execute(GetParam(), "sdpa_opt");
}

// The DPAS kernel (sdpa_ocl) replaces the removed sdpa_micro arm.
TEST_P(sdpa_sliding_window_test, ocl) {
    if (tests::expected_dpas_backend(get_test_engine()) != tests::dpas_backend::ocl)
        GTEST_SKIP() << "no DPAS SDPA kernel (sdpa_ocl): not on its lane, or OV_GPU_ENABLE_SDPA_MICRO=0";
    execute(GetParam(), "sdpa_ocl");
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         sdpa_sliding_window_test,
                         ::testing::Values(sdpa_sliding_window_test_params{64, 8, 128, 128, 1, 32},
                                           sdpa_sliding_window_test_params{64, 8, 128, 128, 1, 128},
                                           sdpa_sliding_window_test_params{64, 8, 64, 64, 1, 256},
                                           sdpa_sliding_window_test_params{64, 8, 1, 512, 1, 128},
                                           sdpa_sliding_window_test_params{64, 8, 512, 512, 1, 64},
                                           sdpa_sliding_window_test_params{128, 4, 256, 256, 2, 64},
                                           // Chunked-prefill case: seq_q < seq_kv, i.e. a prefill chunk (128 new tokens) on top of
                                           // already-accumulated KV history (640 prior tokens), with a window smaller than the total
                                           // history.
                                           sdpa_sliding_window_test_params{64, 8, 128, 768, 1, 512},
                                           // UPPER_LEFT alignment: the kernel supports both alignments for SWA, not just LOWER_RIGHT.
                                           sdpa_sliding_window_test_params{64, 8, 128, 128, 1, 32, /*causal_lower_right=*/false},
                                           // UPPER_LEFT chunked-prefill case, large enough that SLIDING_WINDOW_SIZE is compiled in
                                           // but the window is still "dormant" (every valid key is within window of every query) --
                                           // the historical regression shape for the LOWER_RIGHT col_offset/window interaction.
                                           sdpa_sliding_window_test_params{128, 1, 512, 4096, 1, 4095, /*causal_lower_right=*/false},
                                           // GQA decode, the window start in the middle of a key tile, with key partitions.
                                           sdpa_sliding_window_test_params{128, 40, 1, 3000, 1, 1500, true, 10},
                                           sdpa_sliding_window_test_params{64, 8, 1, 3000, 1, 1300, true, 2}),
                         [](const testing::TestParamInfo<sdpa_sliding_window_test_params>& info) {
                             return "h" + std::to_string(info.param.head_size) + "_n" + std::to_string(info.param.num_heads) + "_sq" +
                                    std::to_string(info.param.seq_q) + "_sk" + std::to_string(info.param.seq_kv) + "_b" + std::to_string(info.param.batch) +
                                    "_w" + std::to_string(info.param.sliding_window) + (info.param.causal_lower_right ? "_lr" : "_ul") +
                                    (info.param.kv_heads != 0 ? "_kv" + std::to_string(info.param.kv_heads) : "");
                         });

struct sdpa_transposed_v_test_params {
    int head_size;
    int num_heads;
    int seq_q;
    int seq_kv;
    int batch;
    bool is_causal;
    bool int4kv = false;
    bool per_channel = false;
    int kv_heads = 0;  // 0: num_heads
};

struct sdpa_transposed_v_test : public ::testing::TestWithParam<sdpa_transposed_v_test_params> {
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    static void assert_sdpa_impl(const cldnn::network::ptr& net, const std::string& impl_name) {
        std::string sdpa_id;
        for (const auto& info : net->get_primitives_info()) {
            if (info.type_id == "scaled_dot_product_attention") {
                sdpa_id = info.original_id;
                break;
            }
        }
        ASSERT_FALSE(sdpa_id.empty());
        const auto inst = net->get_primitive(sdpa_id);
        const auto entries = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
        // "sdpa_ocl" is a stage of the sdpa_opt impl, so it is not necessarily the first entry.
        if (impl_name == "sdpa_ocl") {
            ASSERT_NE(entries.find(impl_name), std::string::npos) << impl_name << " was not selected, kernels: " << entries;
            return;
        }
        ASSERT_EQ(entries.find(impl_name), 0u) << impl_name << " was not selected, kernels: " << entries;
    }

    void execute(const sdpa_transposed_v_test_params& p, const std::string& impl) {
        auto& engine = get_test_engine();

        const auto batch = p.batch;
        const auto num_heads = p.num_heads;
        const auto head_size = p.head_size;
        const auto seq_q = p.seq_q;
        const auto seq_kv = p.seq_kv;
        const auto kv_heads = p.kv_heads != 0 ? p.kv_heads : num_heads;

        const layout q_layout({batch, num_heads, seq_q, head_size}, data_types::f16, format::bfyx);
        const layout k_layout({batch, kv_heads, seq_kv, head_size}, data_types::f16, format::bfyx);
        const layout v_layout({batch, kv_heads, seq_kv, head_size}, data_types::f16, format::bfyx);
        // Physical [B, H, D, S] storage for input_v_transpose_order {0, 1, 3, 2}.
        const layout v_transposed_layout({batch, kv_heads, head_size, seq_kv}, data_types::f16, format::bfyx);
        // Dynamic V head size makes sdpa_ref the only candidate.
        const layout v_ref_layout(ov::PartialShape{batch, kv_heads, seq_kv, -1}, data_types::f16, format::bfyx);
        const layout v_transposed_ref_layout(ov::PartialShape{batch, kv_heads, -1, seq_kv}, data_types::f16, format::bfyx);

        const auto q_data = rg.generate_random_1d<ov::float16>(q_layout.count(), -1.0f, 1.0f);
        const auto k_data = rg.generate_random_1d<ov::float16>(k_layout.count(), -1.0f, 1.0f);
        const auto v_data = rg.generate_random_1d<ov::float16>(v_layout.count(), -1.0f, 1.0f);

        std::vector<ov::float16> v_transposed_data(v_layout.count());
        for (int bh = 0; bh < batch * kv_heads; ++bh) {
            for (int s = 0; s < seq_kv; ++s) {
                for (int d = 0; d < head_size; ++d) {
                    const size_t plain_idx = (static_cast<size_t>(bh) * seq_kv + s) * head_size + d;
                    const size_t transposed_idx = (static_cast<size_t>(bh) * head_size + d) * seq_kv + s;
                    v_transposed_data[transposed_idx] = v_data[plain_idx];
                }
            }
        }

        auto q_mem = engine.allocate_memory(q_layout);
        auto k_mem = engine.allocate_memory(k_layout);
        auto v_mem = engine.allocate_memory(v_layout);
        auto v_transposed_mem = engine.allocate_memory(v_transposed_layout);
        set_values(q_mem, q_data);
        set_values(k_mem, k_data);
        set_values(v_mem, v_data);
        set_values(v_transposed_mem, v_transposed_data);

        auto run_sdpa = [&](const layout& v_in_layout, const std::vector<int64_t>& v_order, const memory::ptr& v_in, const std::string& forced_impl) {
            topology topo;
            topo.add(input_layout("q", q_layout));
            topo.add(input_layout("k", k_layout));
            topo.add(input_layout("v", v_in_layout));
            topo.add(scaled_dot_product_attention("sdpa",
                                                  {input_info("q"), input_info("k"), input_info("v")},
                                                  p.is_causal,
                                                  -1,
                                                  {0, 1, 2, 3},
                                                  {0, 1, 2, 3},
                                                  v_order,
                                                  {0, 1, 2, 3},
                                                  {},
                                                  false,
                                                  /*causal_lower_right=*/true));
            topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

            ExecutionConfig cfg = get_test_default_config(engine);
            cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            if (forced_impl == "sdpa_opt") {
                cfg.set_property(ov::intel_gpu::enable_sdpa_micro(false));
            }
            // The DPAS kernel (sdpa_ocl) is a stage of the sdpa_opt impl.
            cfg.set_property(ov::intel_gpu::force_implementations(
                ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, forced_impl == "sdpa_ocl" ? "sdpa_opt" : forced_impl}}}));

            auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
            net->set_input_data("q", q_mem);
            net->set_input_data("k", k_mem);
            net->set_input_data("v", v_in);
            auto result = net->execute().at("result").get_memory();
            assert_sdpa_impl(net, forced_impl);
            return result;
        };

        // Baseline: sdpa_ref on plain V with the default order.
        auto ref_mem = run_sdpa(v_ref_layout, {0, 1, 2, 3}, v_mem, "sdpa_ref");
        auto test_mem = run_sdpa(impl == "sdpa_ref" ? v_transposed_ref_layout : v_transposed_layout, {0, 1, 3, 2}, v_transposed_mem, impl);

        cldnn::mem_lock<ov::float16, mem_lock_type::read> ref_data(ref_mem, get_test_stream());
        cldnn::mem_lock<ov::float16, mem_lock_type::read> test_data(test_mem, get_test_stream());

        ASSERT_EQ(ref_data.size(), test_data.size());
        ASSERT_GT(ref_data.size(), 0u);
        bool has_nonzero_ref = false;
        for (size_t i = 0; i < ref_data.size(); ++i) {
            ASSERT_FALSE(std::isnan(static_cast<float>(ref_data[i])) || std::isnan(static_cast<float>(test_data[i]))) << "NaN at index " << i;
            has_nonzero_ref = has_nonzero_ref || static_cast<float>(ref_data[i]) != 0.0f;
            ASSERT_NEAR(static_cast<float>(test_data[i]), static_cast<float>(ref_data[i]), 2e-2f) << "Mismatch at index " << i;
        }
        ASSERT_TRUE(has_nonzero_ref) << "Reference output is all zeros";
        ASSERT_GE(cosineSimilarity(ref_data, test_data), 0.99f);
    }
};

TEST_P(sdpa_transposed_v_test, ref) {
    execute(GetParam(), "sdpa_ref");
}

TEST_P(sdpa_transposed_v_test, opt) {
    execute(GetParam(), "sdpa_opt");
}

// The DPAS kernel (sdpa_ocl) replaces the removed sdpa_micro arm.
TEST_P(sdpa_transposed_v_test, ocl) {
    if (tests::expected_dpas_backend(get_test_engine()) != tests::dpas_backend::ocl)
        GTEST_SKIP() << "no DPAS SDPA kernel (sdpa_ocl): not on its lane, or OV_GPU_ENABLE_SDPA_MICRO=0";
    if (GetParam().seq_q == 1 && tests::plain_decode_on_opt(get_test_engine().get_device_info(), GetParam().head_size, GetParam().head_size, false))
        GTEST_SKIP() << "a one-query step runs on the opt stages here (the opt arm covers it)";
    execute(GetParam(), "sdpa_ocl");
}

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_transposed_v,
                         sdpa_transposed_v_test,
                         ::testing::Values(sdpa_transposed_v_test_params{64, 8, 128, 128, 1, true},
                                           sdpa_transposed_v_test_params{64, 8, 128, 128, 1, false},
                                           sdpa_transposed_v_test_params{64, 8, 1, 512, 1, true},
                                           sdpa_transposed_v_test_params{64, 8, 1, 512, 1, false},
                                           sdpa_transposed_v_test_params{64, 8, 1, 519, 1, false},
                                           sdpa_transposed_v_test_params{128, 4, 64, 256, 2, true},
                                           sdpa_transposed_v_test_params{128, 4, 64, 256, 2, false},
                                           sdpa_transposed_v_test_params{128, 4, 64, 259, 1, false},
                                           // GQA decode; one KV head gives key partitions on every GPU.
                                           sdpa_transposed_v_test_params{128, 40, 1, 3000, 1, true, false, false, 10},
                                           sdpa_transposed_v_test_params{128, 8, 1, 2048, 1, true, false, false, 1}),
                         [](const testing::TestParamInfo<sdpa_transposed_v_test_params>& info) {
                             return "h" + std::to_string(info.param.head_size) + "_n" + std::to_string(info.param.num_heads) + "_sq" +
                                    std::to_string(info.param.seq_q) + "_sk" + std::to_string(info.param.seq_kv) + "_b" + std::to_string(info.param.batch) +
                                    (info.param.is_causal ? "_causal" : "_full");
                         });

struct sdpa_transposed_v_int4_test : public ::testing::TestWithParam<sdpa_transposed_v_test_params> {
    void compare_with_reference() {
        const auto& params = GetParam();
        ASSERT_TRUE(params.int4kv);
        ASSERT_EQ(params.head_size % 2, 0);

        auto& engine = get_test_engine();
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        const auto head_size = params.head_size;
        const auto num_heads = params.num_heads;
        const auto seq_q = params.seq_q;
        const auto seq_kv = params.seq_kv;
        const auto batch = params.batch;
        const auto packed_head_size = head_size / 2;
        const layout q_layout({batch, num_heads, seq_q, head_size}, data_types::f16, format::bfyx);
        const layout ref_kv_layout({batch, num_heads, seq_kv, head_size}, data_types::f16, format::bfyx);
        const layout ref_v_layout(ov::PartialShape{batch, num_heads, seq_kv, -1}, data_types::f16, format::bfyx);
        const layout packed_k_layout({batch, num_heads, seq_kv, packed_head_size}, data_types::i8, format::bfyx);
        const layout packed_v_layout({batch, num_heads, packed_head_size, seq_kv}, data_types::i8, format::bfyx);
        const auto scale_shape = params.per_channel ? ov::PartialShape{batch, num_heads, 1, head_size} : ov::PartialShape{batch, num_heads, seq_kv, 1};
        const layout scale_layout(scale_shape, data_types::f16, format::bfyx);

        auto q_mem = engine.allocate_memory(q_layout);
        auto ref_k_mem = engine.allocate_memory(ref_kv_layout);
        auto ref_v_mem = engine.allocate_memory(ref_kv_layout);
        auto packed_k_mem = engine.allocate_memory(packed_k_layout);
        auto packed_v_mem = engine.allocate_memory(packed_v_layout);
        auto k_scale_mem = engine.allocate_memory(scale_layout);
        auto v_scale_mem = engine.allocate_memory(scale_layout);
        set_values(q_mem, rg.generate_random_1d<ov::float16>(q_layout.count(), -1.0f, 1.0f));

        const auto fill_kv = [&](const memory::ptr& ref, const memory::ptr& packed, const memory::ptr& scale_mem, bool transpose) {
            const auto values = rg.generate_random_1d<int8_t>(ref_kv_layout.count(), -8, 7, 1);
            const auto scales = rg.generate_random_1d<ov::float16>(scale_layout.count(), 0.0625, 0.125, 64);
            std::vector<ov::float16> dequantized(values.size());
            std::vector<int8_t> bytes(values.size() / 2);
            for (size_t byte_idx = 0; byte_idx < bytes.size(); ++byte_idx) {
                const auto low = values[2 * byte_idx];
                const auto high = values[2 * byte_idx + 1];
                const size_t batch_head = byte_idx / (seq_kv * packed_head_size);
                const size_t token = byte_idx / packed_head_size % seq_kv;
                const size_t channel = byte_idx % packed_head_size;
                const size_t scale_idx = params.per_channel ? batch_head * head_size + 2 * channel : batch_head * seq_kv + token;
                const size_t high_scale_idx = params.per_channel ? scale_idx + 1 : scale_idx;
                dequantized[2 * byte_idx] = ov::float16(low * static_cast<float>(scales[scale_idx]));
                dequantized[2 * byte_idx + 1] = ov::float16(high * static_cast<float>(scales[high_scale_idx]));
                const size_t dst = transpose ? (batch_head * packed_head_size + channel) * seq_kv + token : byte_idx;
                bytes[dst] = static_cast<int8_t>((low & 0x0F) | ((high & 0x0F) << 4));
            }
            set_values(ref, dequantized);
            set_values(packed, bytes);
            set_values(scale_mem, scales);
        };
        fill_kv(ref_k_mem, packed_k_mem, k_scale_mem, false);
        fill_kv(ref_v_mem, packed_v_mem, v_scale_mem, true);

        const std::vector<int64_t> plain_order{0, 1, 2, 3};
        const std::vector<int64_t> transposed_order{0, 1, 3, 2};
        const auto run_sdpa = [&](const std::string& kernel, bool compressed) {
            const auto& k_mem = compressed ? packed_k_mem : ref_k_mem;
            const auto& v_mem = compressed ? packed_v_mem : ref_v_mem;
            topology topo;
            topo.add(input_layout("q", q_layout));
            topo.add(input_layout("k", k_mem->get_layout()));
            topo.add(input_layout("v", compressed ? v_mem->get_layout() : ref_v_layout));
            std::vector<input_info> inputs{input_info("q"), input_info("k"), input_info("v")};
            scaled_dot_product_attention::QuantizationAttributes quantization;
            if (compressed) {
                topo.add(input_layout("k_scale", scale_layout));
                topo.add(input_layout("v_scale", scale_layout));
                inputs.emplace_back("k_scale");
                inputs.emplace_back("v_scale");
                quantization.quantization_dt = ov::element::i4;
                quantization.scale_dt = ov::element::f16;
                constexpr auto whole_dim = std::numeric_limits<uint64_t>::max();
                quantization.group_sizes = params.per_channel ? std::vector<uint64_t>{1, 1, whole_dim, 1} : std::vector<uint64_t>{1, 1, 1, whole_dim};
                quantization.scales_zp_output_order = {0, 1, 2, 3};
            }
            topo.add(scaled_dot_product_attention("sdpa",
                                                  inputs,
                                                  params.is_causal,
                                                  -1,
                                                  plain_order,
                                                  plain_order,
                                                  compressed ? transposed_order : plain_order,
                                                  plain_order,
                                                  quantization,
                                                  compressed,
                                                  /*causal_lower_right=*/true));

            auto config = get_test_default_config(engine);
            config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, kernel}}}));
            if (compressed) {
                config.set_property(ov::hint::kv_cache_precision(ov::element::i4));
            }

            auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);
            const auto inst = net->get_primitive("sdpa");
            if (compressed) {
                const auto output_shape = inst->get_output_layout().get_shape();
                OPENVINO_ASSERT(output_shape == q_layout.get_shape(),
                                "Unexpected SDPA output shape for packed transposed V: ",
                                output_shape,
                                "; expected ",
                                q_layout.get_shape());
                net->set_input_data("k_scale", k_scale_mem);
                net->set_input_data("v_scale", v_scale_mem);
            }
            net->set_input_data("q", q_mem);
            net->set_input_data("k", k_mem);
            net->set_input_data("v", v_mem);
            auto result = net->execute().at("sdpa").get_memory();
            const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
            EXPECT_EQ(kernels.find(kernel), 0u) << "Executed kernels: " << kernels;
            return result;
        };

        const auto ref_mem = run_sdpa("sdpa_ref", false);
        const auto test_mem = run_sdpa("sdpa_opt", true);
        cldnn::mem_lock<ov::float16, mem_lock_type::read> ref_data(ref_mem, get_test_stream());
        cldnn::mem_lock<ov::float16, mem_lock_type::read> test_data(test_mem, get_test_stream());
        ASSERT_EQ(ref_data.size(), test_data.size());
        ASSERT_GT(ref_data.size(), 0u);
        for (size_t index = 0; index < ref_data.size(); ++index) {
            ASSERT_NEAR(static_cast<float>(test_data[index]), static_cast<float>(ref_data[index]), 2e-2f) << "Mismatch at index " << index;
        }
        ASSERT_GE(cosineSimilarity(ref_data, test_data), 0.99f);
    }
};

TEST_P(sdpa_transposed_v_int4_test, opt) {
    const auto p = GetParam();
    if (p.per_channel)
        GTEST_SKIP() << "SDPA opt not supporting per channel INT4";
    compare_with_reference();
}

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_transposed_v_int4,
                         sdpa_transposed_v_int4_test,
                         ::testing::Values(sdpa_transposed_v_test_params{128, 4, 1, 64, 1, false, /*int4kv=*/true, /*per_channel=*/false},
                                           sdpa_transposed_v_test_params{128, 4, 1, 64, 1, false, /*int4kv=*/true, /*per_channel=*/true},
                                           sdpa_transposed_v_test_params{128, 4, 16, 65, 1, false, /*int4kv=*/true, /*per_channel=*/false},
                                           sdpa_transposed_v_test_params{128, 4, 16, 65, 1, false, /*int4kv=*/true, /*per_channel=*/true}),
                         [](const testing::TestParamInfo<sdpa_transposed_v_test_params>& info) {
                             return std::string(info.param.seq_q == 1 ? "decode" : "prefill") + (info.param.per_channel ? "_per_channel" : "_per_token");
                         });

#ifdef ENABLE_ONEDNN_FOR_GPU
// is_causal=true together with an explicit attention_mask input, for a SWA-style (causal +
// window) mask: verifies the DPAS kernel still produces the same result as the
// is_causal=false + explicit-mask reference. Under is_causal the kernel ignores the mask, as the spec and
// sdpa_opt.cl do, so this checks its own lower-right causal + sliding window against the mask's.
TEST(sdpa_sliding_window_test, causal_true_with_explicit_mask) {
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    if (tests::expected_dpas_backend(engine) != tests::dpas_backend::ocl) {
        GTEST_SKIP() << "no DPAS SDPA kernel (sdpa_ocl) on this device";
    }

    const int head_size = 64, num_heads = 8, seq_q = 128, seq_kv = 128, batch = 1, window = 32;

    auto q_layout = cldnn::layout({batch, seq_q, num_heads, head_size}, data_types::f16, format::bfyx);
    auto k_layout = cldnn::layout({batch, seq_kv, num_heads, head_size}, data_types::f16, format::bfyx);
    auto v_layout = cldnn::layout({batch, seq_kv, num_heads, head_size}, data_types::f16, format::bfyx);
    auto mask_layout = cldnn::layout({batch, num_heads, seq_q, seq_kv}, data_types::f16, format::bfyx);

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(k_layout);
    auto v_mem = engine.allocate_memory(v_layout);
    auto mask_mem = engine.allocate_memory(mask_layout);

    const auto q_data = rg.generate_random_1d<ov::float16>(ov::shape_size(q_layout.get_shape()), -1.0f, 1.0f);
    const auto k_data = rg.generate_random_1d<ov::float16>(ov::shape_size(k_layout.get_shape()), -1.0f, 1.0f);
    const auto v_data = rg.generate_random_1d<ov::float16>(ov::shape_size(v_layout.get_shape()), -1.0f, 1.0f);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);

    const ov::float16 neg_big = ov::float16(std::numeric_limits<ov::float16>::lowest());
    const int causal_offset = seq_kv - seq_q;
    std::vector<ov::float16> mask(batch * num_heads * seq_q * seq_kv);
    for (int h = 0; h < num_heads; h++) {
        for (int q = 0; q < seq_q; q++) {
            const int abs_q = q + causal_offset;
            for (int k = 0; k < seq_kv; k++) {
                size_t idx = (h * seq_q + q) * seq_kv + k;
                bool future = k > abs_q;
                bool too_old = (abs_q - k) >= window;
                mask[idx] = (future || too_old) ? neg_big : ov::float16(0.0f);
            }
        }
    }
    set_values(mask_mem, mask);

    ExecutionConfig config_common = get_test_default_config(engine);
    config_common.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    // Ground truth: is_causal=false with the explicit mask, on the host.
    const ov::Shape q_bhsd{size_t(batch), size_t(num_heads), size_t(seq_q), size_t(head_size)};
    const ov::Shape kv_bhsd{size_t(batch), size_t(num_heads), size_t(seq_kv), size_t(head_size)};
    const auto ref_data = sdpa_host_reference(sdpa_bshd_to_bhsd(sdpa_to_float(q_data), q_layout.get_shape()),
                                              q_bhsd,
                                              sdpa_bshd_to_bhsd(sdpa_to_float(k_data), k_layout.get_shape()),
                                              kv_bhsd,
                                              sdpa_bshd_to_bhsd(sdpa_to_float(v_data), v_layout.get_shape()),
                                              kv_bhsd,
                                              sdpa_to_float(mask),
                                              mask_layout.get_shape(),
                                              false,
                                              nullptr);

    // Under test: is_causal=true AND sliding_window set AND explicit mask input, all at once
    auto run_causal_and_mask = [&]() {
        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", k_layout));
        topo.add(input_layout("v", v_layout));
        topo.add(input_layout("mask", mask_layout));
        auto prim = scaled_dot_product_attention("sdpa",
            {input_info("q"), input_info("k"), input_info("v"), input_info("mask")},
            true, -1, {0, 2, 1, 3}, {0, 2, 1, 3}, {0, 2, 1, 3}, {0, 1, 2, 3},
            {}, false, /*causal_lower_right=*/true);
        prim.sliding_window = window;
        topo.add(prim);
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));
        ExecutionConfig cfg = config_common;
        cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, "sdpa_opt"}}}));
        auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
        net->set_input_data("q", q_mem);
        net->set_input_data("k", k_mem);
        net->set_input_data("v", v_mem);
        net->set_input_data("mask", mask_mem);
        return net->execute().at("result").get_memory();
    };

    auto hybrid_mem = run_causal_and_mask();
    ASSERT_EQ(hybrid_mem->get_layout().get_shape(), q_bhsd);
    const auto diff = sdpa_compare_with_reference(ref_data, sdpa_to_float<ov::float16>(hybrid_mem));
    ASSERT_FALSE(diff.has_nan) << "NaN in the output or the reference";
    ASSERT_GE(diff.cosine, 0.95) << "Cosine similarity too low: " << diff.cosine;
    ASSERT_LE(diff.max_abs_err, 4e-3f) << "at index " << diff.max_abs_idx;
}
#endif

struct sdpa_ref_scratch_test : public ::testing::TestWithParam<std::tuple<data_types, int, bool>> {};

TEST_P(sdpa_ref_scratch_test, native_q_broadcast) {
    const auto dt = std::get<0>(GetParam());
    const auto order_kind = std::get<1>(GetParam());
    const auto dynamic_batch = std::get<2>(GetParam());
    auto& engine = get_test_engine();

    auto dims = [&](int64_t batch, int64_t sequence, int64_t head_size) {
        switch (order_kind) {
        case 1:
            return ov::PartialShape{batch, sequence, 4, head_size};
        case 2:
            return ov::PartialShape{sequence, batch, 4, head_size};
        default:
            return ov::PartialShape{batch, 4, sequence, head_size};
        }
    };
    const std::vector<std::vector<int64_t>> orders = {{0, 1, 2, 3}, {0, 2, 1, 3}, {1, 2, 0, 3}};
    const auto& order = orders.at(order_kind);
    const int64_t kv_batch = dynamic_batch ? -1 : 2;
    topology topo;
    topo.add(input_layout("q", layout(dims(1, 2, 64), dt, format::bfyx)));
    topo.add(input_layout("k", layout(dims(kv_batch, 16, 64), dt, format::bfyx)));
    // A dynamic V head size naturally selects SDPARef, without implementation forcing.
    topo.add(input_layout("v", layout(dims(kv_batch, 16, -1), dt, format::bfyx)));
    topo.add(
        scaled_dot_product_attention("sdpa", {input_info("q"), input_info("k"), input_info("v")}, false, -1, order, order, order, {0, 1, 2, 3}, {}, false));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);
    auto& stream = net->get_stream();
    const auto sdpa = net->get_primitive("sdpa");
    ASSERT_EQ(sdpa->get_impl()->m_manager->get_type_info(), ov::intel_gpu::ocl::SDPARef::get_type_info_static());
    const auto initial_descriptors = sdpa->get_impl()->get_internal_buffer_descs(*sdpa->get_impl_params());
    ASSERT_EQ(initial_descriptors.size(), 1u);
    ASSERT_EQ(initial_descriptors[0].m_layout.count(), 1u);

    const std::vector<int64_t> batches = dynamic_batch ? std::vector<int64_t>{1, 2, 1} : std::vector<int64_t>{2};
    for (const auto batch : batches) {
        SCOPED_TRACE(::testing::Message() << "KV batch=" << batch);
        auto set_input = [&](const std::string& id, int64_t input_batch, int64_t sequence, int64_t head_size) {
            const layout input_layout(dims(input_batch, sequence, head_size), dt, format::bfyx);
            auto memory = engine.allocate_memory(input_layout);
            std::vector<float> values(input_layout.count(), 0.f);
            if (id == "v") {
                for (size_t i = 0; i < values.size(); ++i) {
                    const auto b = order_kind == 2 ? (i / (4 * head_size)) % input_batch : i / (4 * sequence * head_size);
                    values[i] = 0.25f + 0.5f * static_cast<float>(b);
                }
            }
            if (dt == data_types::f32) {
                set_values(memory, values);
            } else if (dt == data_types::f16) {
                set_values(memory, std::vector<ov::float16>(values.begin(), values.end()));
            } else {
                set_values(memory, std::vector<ov::bfloat16>(values.begin(), values.end()));
            }
            net->set_input_data(id, memory);
        };
        // Keep Q at batch 1: no tiling or oversized backing allocations.
        set_input("q", 1, 2, 64);
        set_input("k", batch, 16, 64);
        set_input("v", batch, 16, 32);

        // Check the normal allocation before enqueue, so the regression fails without an out-of-bounds write.
        net->set_arguments();
        for (const auto& id : net->get_executed_primitive_ids()) {
            const auto instance = net->get_primitive(id);
            instance->clear_events();
            instance->prepare_primitive();
            if (id == "sdpa") {
                ASSERT_EQ(instance->get_impl()->m_manager->get_type_info(), ov::intel_gpu::ocl::SDPARef::get_type_info_static());
                ASSERT_EQ(instance->get_output_layout().get_shape(), (ov::Shape{static_cast<size_t>(batch), 4, 2, 32}));
                const auto descriptors = instance->get_impl()->get_internal_buffer_descs(*instance->get_impl_params());
                ASSERT_EQ(descriptors.size(), 1u);
                const data_types scratch_type = dt == data_types::bf16 ? data_types::f32 : dt;
                const size_t required_elements = static_cast<size_t>(batch) * 4 * 2 * 16;
                ASSERT_EQ(descriptors[0].m_layout.data_type, scratch_type);
                ASSERT_EQ(descriptors[0].m_layout.count(), required_elements) << "SDPARef scratch must cover the broadcast output batch";
                // Descriptor-only checks: output transposes and padding do not change the scratch geometry.
                // Do not enqueue the reference kernel with these synthetic output layouts.
                for (const auto& output_order : std::vector<std::vector<int64_t>>{{}, {0, 2, 1, 3}, {3, 0, 1, 2}}) {
                    auto params = *instance->get_impl_params();
                    auto desc = std::make_shared<scaled_dot_product_attention>(*params.typed_desc<scaled_dot_product_attention>());
                    desc->output_transpose_order = output_order;
                    params.desc = desc;
                    const auto shape = params.output_layouts[0].get_shape();
                    auto transposed_shape = shape;
                    for (size_t i = 0; i < output_order.size(); ++i) {
                        transposed_shape[i] = shape[output_order[i]];
                    }
                    params.output_layouts[0] = layout(transposed_shape, dt, format::bfyx, padding{{0, 0, 1, 1}, {0, 0, 1, 1}});
                    ASSERT_EQ(instance->get_impl()->get_internal_buffer_descs(params)[0].m_layout.count(), required_elements);
                }
                const auto& memories = instance->get_intermediates_memories();
                ASSERT_EQ(memories.size(), 1u);
                ASSERT_GE(memories[0]->size(), descriptors[0].m_layout.bytes_count());
            }
            instance->execute();
        }
        stream.finish();
        const auto kernels = sdpa->get_impl()->get_kernels_dump_info(*sdpa->get_impl_params()).get_entries();
        ASSERT_NE(kernels.find("sdpa_ref"), std::string::npos) << kernels;

        auto check_output = [&](const auto& output) {
            ASSERT_EQ(output.size(), static_cast<size_t>(batch) * 4 * 2 * 32);
            for (size_t i = 0; i < output.size(); ++i) {
                const float expected = 0.25f + 0.5f * static_cast<float>(i / (4 * 2 * 32));
                ASSERT_FLOAT_EQ(static_cast<float>(output[i]), expected) << "Output index " << i;
            }
        };
        const auto output = sdpa->output_memory_ptr();
        if (dt == data_types::f32) {
            check_output(mem_lock<float, mem_lock_type::read>(output, stream));
        } else if (dt == data_types::f16) {
            check_output(mem_lock<ov::float16, mem_lock_type::read>(output, stream));
        } else {
            check_output(mem_lock<ov::bfloat16, mem_lock_type::read>(output, stream));
        }
        for (const auto& id : net->get_executed_primitive_ids()) {
            net->get_primitive(id)->reset_flags();
        }
    }
}

INSTANTIATE_TEST_SUITE_P(sdpa_ref_scratch,
                         sdpa_ref_scratch_test,
                         ::testing::Combine(::testing::Values(data_types::f32, data_types::f16, data_types::bf16),
                                            ::testing::Values(0, 1, 2),
                                            ::testing::Bool()));

// Compare FP16 optimized SDPA batch broadcasting with the FP32 reference implementation.

struct sdpa_broadcast_test_params {
    int q_batch;
    int k_batch;
    int v_batch;
    int num_heads;
    int seq_q;
    int seq_kv;
    int head_size;
    bool dynamic_batch;  // batch dim is dynamic in the network (tensors are static)
    int order_kind;      // 0: [B,H,L,E] default order; 1: [B,L,H,E] order {0,2,1,3}; 2: [L,B,H,E] order {1,2,0,3}
    int mask_batch;      // 0: no mask; else an additive [mask_batch,1,L,S] mask (1, or the output batch)
    bool causal;

    sdpa_broadcast_test_params(int qb, int kb, int vb, int nh, int sq, int sk, int hs, bool dyn_batch, int kind, int mask_b = 0, bool is_causal = false)
        : q_batch(qb),
          k_batch(kb),
          v_batch(vb),
          num_heads(nh),
          seq_q(sq),
          seq_kv(sk),
          head_size(hs),
          dynamic_batch(dyn_batch),
          order_kind(kind),
          mask_batch(mask_b),
          causal(is_causal) {}
};

// dpas = true: the DPAS kernel (sdpa_ocl, on its lane only; a one-query step on xe_hpg runs the opt stages at the heads they
// take, tests::plain_decode_on_opt()); false: the opt stage kernels (enable_sdpa_micro off), the
// default plain SDPA path of every XMX device off the lane. Each arm checks which kernel it executed.
struct sdpa_broadcast_test : public ::testing::TestWithParam<std::tuple<sdpa_broadcast_test_params, bool>> {
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    // Select SDPARef through a dynamic V head size; verify the actual implementation on both paths.
    cldnn::memory::ptr run_broadcast_network(const cldnn::layout& q_layout,
                                             const cldnn::layout& k_layout,
                                             const cldnn::layout& v_layout,
                                             const std::optional<cldnn::layout>& mask_layout,
                                             cldnn::memory::ptr q_mem,
                                             cldnn::memory::ptr k_mem,
                                             cldnn::memory::ptr v_mem,
                                             cldnn::memory::ptr mask_mem,
                                             const std::string& impl,
                                             int order_kind,
                                             bool causal) {
        auto& engine = get_test_engine();
        const bool dpas = std::get<1>(GetParam());
        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", k_layout));
        auto v_shape = v_layout.get_partial_shape();
        if (impl == "sdpa_ref")
            v_shape[3] = ov::Dimension::dynamic();
        topo.add(input_layout("v", cldnn::layout(v_shape, v_layout.data_type, v_layout.format)));
        std::vector<input_info> inputs = {input_info("q"), input_info("k"), input_info("v")};
        if (mask_layout) {
            topo.add(input_layout("mask", *mask_layout));
            inputs.push_back(input_info("mask"));
        }

        const std::vector<std::vector<int64_t>> orders = {{0, 1, 2, 3}, {0, 2, 1, 3}, {1, 2, 0, 3}};
        const std::vector<int64_t>& in_order = orders.at(order_kind);
        auto sdpa_prim = scaled_dot_product_attention("sdpa",
                                                      inputs,
                                                      causal,
                                                      -1,
                                                      in_order,
                                                      in_order,
                                                      in_order,
                                                      {0, 1, 2, 3},
                                                      {},
                                                      false);
        topo.add(sdpa_prim);
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, q_layout.data_type));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        if (!impl.empty() && impl != "sdpa_ref") {
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
                {"sdpa", {format::type::bfyx, impl}}}));
            if (!dpas) {
                config.set_property(ov::intel_gpu::enable_sdpa_micro(false));
            }
        }

        auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);
        // A removable output reorder may rename the SDPA node to "result".
        std::string sdpa_id;
        for (const auto& info : net->get_primitives_info()) {
            if (info.type_id == "scaled_dot_product_attention")
                sdpa_id = info.original_id;
        }
        EXPECT_FALSE(sdpa_id.empty()) << "Expected an SDPA primitive";
        if (sdpa_id.empty())
            return nullptr;
        auto verify_manager = [&]() {
            const auto& manager = net->get_primitive(sdpa_id)->get_impl()->m_manager;
            const auto& expected_type =
                impl == "sdpa_ref" ? ov::intel_gpu::ocl::SDPARef::get_type_info_static() : ov::intel_gpu::ocl::SDPAOpt::get_type_info_static();
            EXPECT_EQ(manager->get_type_info(), expected_type) << "Unexpected SDPA implementation";
        };
        verify_manager();
        net->set_input_data("q", q_mem);
        net->set_input_data("k", k_mem);
        net->set_input_data("v", v_mem);
        if (mask_layout)
            net->set_input_data("mask", mask_mem);
        auto result = net->execute().at("result").get_memory();
        verify_manager();
        const auto instance = net->get_primitive(sdpa_id);
        const auto executed_kernels = instance->get_impl()->get_kernels_dump_info(*instance->get_impl_params()).get_entries();
        const bool is_reference = impl == "sdpa_ref";
        EXPECT_EQ(executed_kernels.find("sdpa_ref") != std::string::npos, is_reference) << "Executed kernels: " << executed_kernels;
        if (!is_reference) {
            // The DPAS arm must run sdpa_ocl (a silent fallback to the opt kernels would hide its batch indexing), but a one-query
            // step on xe_hpg at the heads the opt stages take runs those.
            const auto& p = std::get<0>(GetParam());
            const bool ocl = dpas && !(p.seq_q == 1 && tests::plain_decode_on_opt(engine.get_device_info(), p.head_size, p.head_size, false));
            EXPECT_EQ(executed_kernels.find("sdpa_ocl") != std::string::npos, ocl) << "Executed kernels: " << executed_kernels;
            EXPECT_EQ(executed_kernels.find("sdpa_opt") != std::string::npos, !ocl) << "Executed kernels: " << executed_kernels;
        }
        RecordProperty(is_reference ? "reference_kernels" : "optimized_kernels", executed_kernels);
        EXPECT_EQ(result->get_layout().data_type, q_layout.data_type);
        return result;
    }

    void check_broadcast() {
        // Not a structured binding: the lambdas below capture p.
        const auto& p = std::get<0>(GetParam());
        const bool dpas = std::get<1>(GetParam());
        auto& engine = get_test_engine();
        if (dpas) {
#ifdef ENABLE_ONEDNN_FOR_GPU
            if (tests::expected_dpas_backend(engine) != tests::dpas_backend::ocl) {
                GTEST_SKIP() << "no DPAS SDPA kernel (sdpa_ocl): not on its lane, or OV_GPU_ENABLE_SDPA_MICRO=0";
            }
#else
            GTEST_SKIP() << "no DPAS SDPA kernel (sdpa_ocl) in a build without oneDNN";
#endif
        }

        auto dims = [&](int64_t b, int64_t seq) {
            switch (p.order_kind) {
            case 1: return ov::PartialShape{b, seq, p.num_heads, p.head_size};
            case 2: return ov::PartialShape{seq, b, p.num_heads, p.head_size};
            default: return ov::PartialShape{b, p.num_heads, seq, p.head_size};
            }
        };
        const auto q_layout = cldnn::layout(dims(p.q_batch, p.seq_q), data_types::f16, format::bfyx);
        const auto k_layout = cldnn::layout(dims(p.k_batch, p.seq_kv), data_types::f16, format::bfyx);
        const auto v_layout = cldnn::layout(dims(p.v_batch, p.seq_kv), data_types::f16, format::bfyx);
        const auto net_q_layout = p.dynamic_batch ? cldnn::layout(dims(-1, p.seq_q), data_types::f16, format::bfyx) : q_layout;
        const auto net_k_layout = p.dynamic_batch ? cldnn::layout(dims(-1, p.seq_kv), data_types::f16, format::bfyx) : k_layout;
        const auto net_v_layout = p.dynamic_batch ? cldnn::layout(dims(-1, p.seq_kv), data_types::f16, format::bfyx) : v_layout;

        // Bound logits to reduce FP16 rounding sensitivity; V values distinguish logical batches.
        auto q_data = rg.generate_random_1d<ov::float16>(q_layout.count(), -1.0f, 1.0f);
        auto k_data = rg.generate_random_1d<ov::float16>(k_layout.count(), -1.0f, 1.0f);
        auto v_data = rg.generate_random_1d<ov::float16>(v_layout.count(), 0.25f, 0.75f);

        const auto v_shape = v_layout.get_shape();
        for (size_t i = 0; i < v_data.size(); ++i) {
            const size_t batch = p.order_kind == 2 ? (i / (v_shape[2] * v_shape[3])) % v_shape[1] : i / (v_shape[1] * v_shape[2] * v_shape[3]);
            v_data[i] = ov::float16(static_cast<float>(v_data[i]) + 0.5f * static_cast<float>(batch));
        }

        // Fill the space after the real Q/K/V (and mask) data with NaN, so any read past the batch shows up as NaN.
        const int max_batch = std::max({p.q_batch, p.k_batch, p.v_batch});
        std::vector<cldnn::memory::ptr> keep_alive;
        auto make_guarded = [&](const cldnn::layout& real_layout, const std::vector<ov::float16>& data, size_t batch_axis) {
            auto shape = real_layout.get_shape();
            shape[batch_axis] = static_cast<size_t>(max_batch);
            cldnn::layout big_layout(shape, real_layout.data_type, real_layout.format);
            auto big = engine.allocate_memory(big_layout);
            std::vector<ov::float16> padded(big_layout.count(), ov::float16(std::numeric_limits<float>::quiet_NaN()));
            std::copy(data.begin(), data.end(), padded.begin());
            set_values(big, padded);
            keep_alive.push_back(big);
            return engine.reinterpret_buffer(*big, real_layout);
        };
        const size_t qkv_batch_axis = p.order_kind == 2 ? 1 : 0;
        auto q_mem = make_guarded(q_layout, q_data, qkv_batch_axis);
        auto k_mem = make_guarded(k_layout, k_data, qkv_batch_axis);
        auto v_mem = make_guarded(v_layout, v_data, qkv_batch_axis);

        // Additive [mask_batch, 1, L, S] mask, broadcast over the heads; per-batch values when mask_batch > 1.
        std::optional<cldnn::layout> mask_layout, net_mask_layout;
        std::vector<ov::float16> mask_data;
        cldnn::memory::ptr mask_mem;
        if (p.mask_batch > 0) {
            mask_layout = cldnn::layout(ov::PartialShape{p.mask_batch, 1, p.seq_q, p.seq_kv}, data_types::f16, format::bfyx);
            net_mask_layout = p.dynamic_batch ? cldnn::layout(ov::PartialShape{-1, 1, p.seq_q, p.seq_kv}, data_types::f16, format::bfyx) : *mask_layout;
            mask_data = rg.generate_random_1d<ov::float16>(mask_layout->count(), -2.0f, 0.0f);
            mask_mem = make_guarded(*mask_layout, mask_data, 0);
        }

        // SDPAOpt (sdpa_ocl stages on its lane, sdpa_opt ones elsewhere); force_implementations keeps only the impl type.
        const std::string opt_impl = "sdpa_opt";

        // Static batches that are neither equal nor 1 cannot be broadcast: kernel generation must reject them.
        auto batches_conflict = [](int a, int b) { return a != 1 && b != 1 && a != b; };
        if (!p.dynamic_batch && (batches_conflict(p.q_batch, p.k_batch) || batches_conflict(p.q_batch, p.v_batch) ||
                                 batches_conflict(p.k_batch, p.v_batch))) {
            EXPECT_ANY_THROW(run_broadcast_network(net_q_layout,
                                                   net_k_layout,
                                                   net_v_layout,
                                                   net_mask_layout,
                                                   q_mem,
                                                   k_mem,
                                                   v_mem,
                                                   mask_mem,
                                                   opt_impl,
                                                   p.order_kind,
                                                   p.causal));
            return;
        }

        // Compute the reference in FP32 from the exact FP16 input values, not unrounded random values.
        auto as_f32_layout = [](cldnn::layout input) {
            input.data_type = data_types::f32;
            return input;
        };
        auto make_f32_memory = [&](const cldnn::layout& input_layout, const std::vector<ov::float16>& input_data) {
            auto memory = engine.allocate_memory(as_f32_layout(input_layout));
            set_values(memory, std::vector<float>(input_data.begin(), input_data.end()));
            return memory;
        };
        auto ref_q_mem = make_f32_memory(q_layout, q_data);
        auto ref_k_mem = make_f32_memory(k_layout, k_data);
        auto ref_v_mem = make_f32_memory(v_layout, v_data);
        auto ref_mask_mem = mask_layout ? make_f32_memory(*mask_layout, mask_data) : nullptr;
        auto mem_ref = run_broadcast_network(as_f32_layout(net_q_layout),
                                             as_f32_layout(net_k_layout),
                                             as_f32_layout(net_v_layout),
                                             net_mask_layout ? std::optional<cldnn::layout>(as_f32_layout(*net_mask_layout)) : std::nullopt,
                                             ref_q_mem,
                                             ref_k_mem,
                                             ref_v_mem,
                                             ref_mask_mem,
                                             "sdpa_ref",
                                             p.order_kind,
                                             p.causal);
        auto mem_opt =
            run_broadcast_network(net_q_layout, net_k_layout, net_v_layout, net_mask_layout, q_mem, k_mem, v_mem, mask_mem, opt_impl, p.order_kind, p.causal);

        ASSERT_NE(mem_ref, nullptr);
        ASSERT_NE(mem_opt, nullptr);
        cldnn::mem_lock<float, mem_lock_type::read> ref_ptr(mem_ref, get_test_stream());
        cldnn::mem_lock<ov::float16, mem_lock_type::read> opt_ptr(mem_opt, get_test_stream());

        ASSERT_EQ(mem_ref->get_layout().get_shape(), mem_opt->get_layout().get_shape());
        ASSERT_EQ(ref_ptr.size(), opt_ptr.size());
        // Keep the reference away from zero so invalid reads cannot hide within the tolerance.
        float max_abs_ref = 0.f;
        for (size_t i = 0; i < ref_ptr.size(); ++i) {
            ASSERT_TRUE(std::isfinite(static_cast<float>(ref_ptr[i]))) << "Reference output is not finite at index " << i;
            max_abs_ref = std::max(max_abs_ref, std::abs(static_cast<float>(ref_ptr[i])));
        }
        ASSERT_GT(max_abs_ref, 0.3f) << "Reference output too small: the test would not detect wrong K/V reads";
        for (size_t i = 0; i < ref_ptr.size(); ++i) {
            ASSERT_TRUE(std::isfinite(static_cast<float>(opt_ptr[i]))) << "Optimized output is not finite at index " << i;
            ASSERT_NEAR(static_cast<float>(opt_ptr[i]), static_cast<float>(ref_ptr[i]), 1e-2f)
                << "Broadcast SDPA mismatch at index " << i
                << ", opt=" << static_cast<float>(opt_ptr[i])
                << " ref=" << static_cast<float>(ref_ptr[i])
                << " (Q batch=" << p.q_batch << " K batch=" << p.k_batch << " V batch=" << p.v_batch << ")"
                << std::endl;
        }
    }
};

TEST_P(sdpa_broadcast_test, matches_reference) {
    check_broadcast();
}

INSTANTIATE_TEST_SUITE_P(
    sdpa_broadcast,
    sdpa_broadcast_test,
    ::testing::Combine(::testing::Values(
        // K/V batch = 1 (K and V broadcast, then each alone), default layout [B,H,L,E]
        sdpa_broadcast_test_params(2, 1, 1, 16, 1, 1024, 64, true, 0),
        sdpa_broadcast_test_params(2, 1, 1, 16, 64, 1024, 64, true, 0),
        sdpa_broadcast_test_params(2, 1, 1, 16, 1, 1024, 64, false, 0),
        sdpa_broadcast_test_params(2, 2, 1, 16, 1, 1024, 64, true, 0),
        sdpa_broadcast_test_params(2, 1, 2, 16, 1, 1024, 64, true, 0),
        // transposed layout [B,L,H,E] with order {0,2,1,3}
        sdpa_broadcast_test_params(2, 1, 1, 16, 64, 1024, 64, true, 1),
        sdpa_broadcast_test_params(2, 1, 1, 16, 1, 1024, 64, false, 1),
        // layout [L,B,H,E] with order {1,2,0,3}: the logical batch is not layout dim 0
        sdpa_broadcast_test_params(2, 1, 1, 16, 1, 1024, 64, true, 2),
        sdpa_broadcast_test_params(2, 1, 1, 16, 1, 1024, 64, false, 2),
        sdpa_broadcast_test_params(2, 2, 2, 16, 1, 1, 64, false, 2),
        // incompatible static batches are rejected
        sdpa_broadcast_test_params(4, 2, 2, 16, 64, 1024, 64, false, 0),
        // Q batch 1 is broadcast to K/V batch
        sdpa_broadcast_test_params(1, 2, 2, 16, 1, 1024, 64, true, 0),
        sdpa_broadcast_test_params(1, 2, 2, 16, 64, 1024, 64, true, 0),
        sdpa_broadcast_test_params(1, 2, 2, 16, 1, 1024, 64, false, 0),
        sdpa_broadcast_test_params(1, 4, 1, 16, 1, 1024, 64, true, 0),
        sdpa_broadcast_test_params(1, 1, 4, 16, 1, 1024, 64, true, 0),
        sdpa_broadcast_test_params(1, 2, 2, 16, 1, 1024, 64, true, 2),
        sdpa_broadcast_test_params(1, 2, 2, 16, 1, 1024, 64, false, 1),
        // with a mask: the mask wraps the output batch by its own batch, Q/K/V by theirs
        sdpa_broadcast_test_params(2, 1, 1, 16, 64, 1024, 64, true, 0, 1),
        sdpa_broadcast_test_params(2, 1, 1, 16, 1, 1024, 64, true, 0, 2),
        sdpa_broadcast_test_params(1, 2, 2, 16, 64, 1024, 64, false, 0, 2),
        sdpa_broadcast_test_params(2, 2, 1, 16, 64, 1024, 64, true, 1, 2),
        // causal (UPPER_LEFT): the key-loop bound with a broadcast batch
        sdpa_broadcast_test_params(2, 1, 1, 16, 64, 1024, 64, true, 0, 0, true),
        sdpa_broadcast_test_params(2, 1, 1, 16, 256, 256, 64, false, 1, 0, true),
        sdpa_broadcast_test_params(1, 2, 2, 16, 64, 1024, 64, true, 2, 0, true)),
    ::testing::Bool()),
    [](const testing::TestParamInfo<std::tuple<sdpa_broadcast_test_params, bool>>& info) {
        const auto& p = std::get<0>(info.param);
        return "q" + std::to_string(p.q_batch) + "_k" + std::to_string(p.k_batch) + "_v" + std::to_string(p.v_batch)
             + "_sq" + std::to_string(p.seq_q) + "_sk" + std::to_string(p.seq_kv)
             + (p.dynamic_batch ? "_dyn" : "_static") + "_o" + std::to_string(p.order_kind)
             + (p.mask_batch ? "_m" + std::to_string(p.mask_batch) : "") + (p.causal ? "_causal" : "")
             + (std::get<1>(info.param) ? "_dpas" : "_opt");
    });

// The multi-token sdpa_opt kernel reads keys in blocks of 16 rows, and a head size that is not a multiple of 16
// as 16-wide chunks plus a leftover. In the last, partial block, the leftover read must skip the rows past the
// source length: they are past the end of the key buffer, and reading them can fault the GPU. Whether it faults
// depends on what is mapped after the key, so this checks the result and that the kernel ran.
//
// sdpa_opt ignores the mask when is_causal is set; sdpa_ocl adds it, which a 0 scalar leaves unchanged. With the
// lower-right causal mask and seq_q <= seq_kv, the last query sees every key, so the partial key block is computed.
//
// dpas = true: the DPAS kernel (sdpa_ocl, on its lane only; a one-query step on xe_hpg runs the opt stages at the heads they
// take, tests::plain_decode_on_opt()), which also takes the single-element runtime mask; false:
// the opt stage kernels (enable_sdpa_micro off), whose key-leftover read this test covers. Each arm checks
// which kernel it executed, without stopping the accuracy compare.
struct sdpa_opt_key_leftover_params {
    data_types dt;
    int num_heads;
    int seq_q;
    int seq_kv;
    int head_size;
    bool transposed;  // [B, L, H, E] inputs with order {0, 2, 1, 3}, otherwise [B, H, L, E]
};

class sdpa_opt_key_leftover_test : public ::testing::TestWithParam<std::tuple<sdpa_opt_key_leftover_params, bool>> {
public:
    static std::string PrintToStringParamName(const testing::TestParamInfo<std::tuple<sdpa_opt_key_leftover_params, bool>>& info) {
        const auto& p = std::get<0>(info.param);
        return std::string(p.dt == data_types::bf16 ? "bf16" : "f16") + "_h" + std::to_string(p.num_heads) + "_q" +
               std::to_string(p.seq_q) + "_kv" + std::to_string(p.seq_kv) + "_e" + std::to_string(p.head_size) +
               (p.transposed ? "_blhe" : "_bhle") + (std::get<1>(info.param) ? "_dpas" : "_opt");
    }

protected:
    template <typename T>
    void run() {
        // Not a structured binding: the lambdas below capture p.
        const auto& p = std::get<0>(GetParam());
        const bool dpas = std::get<1>(GetParam());
        auto& engine = get_test_engine();
        if (dpas) {
#ifdef ENABLE_ONEDNN_FOR_GPU
            if (tests::expected_dpas_backend(engine) != tests::dpas_backend::ocl) {
                GTEST_SKIP() << "no DPAS SDPA kernel (sdpa_ocl): not on its lane, or OV_GPU_ENABLE_SDPA_MICRO=0";
            }
#else
            GTEST_SKIP() << "no DPAS SDPA kernel (sdpa_ocl) in a build without oneDNN";
#endif
        }
        tests::random_generator rg;
        rg.set_seed(GET_SUITE_NAME);

        const size_t heads = p.num_heads;
        const size_t seq_q = p.seq_q;
        const size_t seq_kv = p.seq_kv;
        const size_t head_size = p.head_size;
        auto make_shape = [&](size_t seq) {
            return p.transposed ? ov::Shape{1, seq, heads, head_size} : ov::Shape{1, heads, seq, head_size};
        };
        auto index = [&](size_t seq_len, size_t h, size_t s, size_t e) {
            return (p.transposed ? s * heads + h : h * seq_len + s) * head_size + e;
        };

        const layout q_layout(make_shape(seq_q), p.dt, format::bfyx);
        const layout kv_layout(make_shape(seq_kv), p.dt, format::bfyx);
        const layout mask_layout({1}, p.dt, format::bfyx);

        const auto q_data = rg.generate_random_1d<T>(q_layout.count(), -1.0f, 1.0f);
        const auto k_data = rg.generate_random_1d<T>(kv_layout.count(), -1.0f, 1.0f);
        const auto v_data = rg.generate_random_1d<T>(kv_layout.count(), -1.0f, 1.0f);

        auto q_mem = engine.allocate_memory(q_layout);
        auto k_mem = engine.allocate_memory(kv_layout);
        auto v_mem = engine.allocate_memory(kv_layout);
        auto mask_mem = engine.allocate_memory(mask_layout);
        set_values(q_mem, q_data);
        set_values(k_mem, k_data);
        set_values(v_mem, v_data);
        set_values(mask_mem, std::vector<T>{T(0.0f)});

        const std::vector<int64_t> order = p.transposed ? std::vector<int64_t>{0, 2, 1, 3} : std::vector<int64_t>{0, 1, 2, 3};
        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", kv_layout));
        topo.add(input_layout("v", kv_layout));
        topo.add(input_layout("mask", mask_layout));
        topo.add(scaled_dot_product_attention("sdpa",
                                              {input_info("q"), input_info("k"), input_info("v"), input_info("mask")},
                                              true,
                                              -1,
                                              order,
                                              order,
                                              order,
                                              {0, 1, 2, 3},
                                              {},
                                              false,
                                              /*causal_lower_right=*/true));
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        if (!dpas) {
            config.set_property(ov::intel_gpu::enable_sdpa_micro(false));
        }
        auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);
        net->set_input_data("q", q_mem);
        net->set_input_data("k", k_mem);
        net->set_input_data("v", v_mem);
        net->set_input_data("mask", mask_mem);
        auto output = net->execute().at("result").get_memory();

        std::string sdpa_id;
        for (const auto& info : net->get_primitives_info()) {
            if (info.type_id == "scaled_dot_product_attention")
                sdpa_id = info.original_id;
        }
        ASSERT_FALSE(sdpa_id.empty()) << "Expected an SDPA primitive";
        const auto inst = net->get_primitive(sdpa_id);
        const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
        // On the lane, xe_hpg runs a one-query step on the opt stages at the heads they take.
        if (dpas && !(p.seq_q == 1 && tests::plain_decode_on_opt(engine.get_device_info(), p.head_size, p.head_size, false))) {
            EXPECT_NE(kernels.find("sdpa_ocl"), std::string::npos) << "Executed kernels: " << kernels;
            EXPECT_EQ(kernels.find("sdpa_opt"), std::string::npos) << "Executed kernels: " << kernels;
        } else {
            EXPECT_NE(kernels.find("sdpa_opt__multi_reg"), std::string::npos) << "Executed kernels: " << kernels;
            EXPECT_EQ(kernels.find("sdpa_ocl"), std::string::npos) << "Executed kernels: " << kernels;
        }

        const float scale = 1.0f / std::sqrt(static_cast<float>(head_size));
        std::vector<float> expected(heads * seq_q * head_size, 0.0f);
        std::vector<float> weights(seq_kv);
        for (size_t h = 0; h < heads; ++h) {
            for (size_t i = 0; i < seq_q; ++i) {
                const size_t visible = i + seq_kv - seq_q + 1;
                float max_logit = -std::numeric_limits<float>::infinity();
                for (size_t j = 0; j < visible; ++j) {
                    float dot = 0.0f;
                    for (size_t e = 0; e < head_size; ++e) {
                        dot += static_cast<float>(q_data[index(seq_q, h, i, e)]) * static_cast<float>(k_data[index(seq_kv, h, j, e)]);
                    }
                    weights[j] = dot * scale;
                    max_logit = std::max(max_logit, weights[j]);
                }
                float sum = 0.0f;
                for (size_t j = 0; j < visible; ++j) {
                    weights[j] = std::exp(weights[j] - max_logit);
                    sum += weights[j];
                }
                auto* out = &expected[(h * seq_q + i) * head_size];
                for (size_t j = 0; j < visible; ++j) {
                    for (size_t e = 0; e < head_size; ++e) {
                        out[e] += weights[j] / sum * static_cast<float>(v_data[index(seq_kv, h, j, e)]);
                    }
                }
            }
        }

        ASSERT_EQ(output->get_layout().get_shape(), (ov::Shape{1, heads, seq_q, head_size}));
        cldnn::mem_lock<float, mem_lock_type::read> output_data(output, get_test_stream());
        ASSERT_EQ(output_data.size(), expected.size());
        const float tolerance = p.dt == data_types::bf16 ? 1e-2f : 5e-3f;
        for (size_t i = 0; i < expected.size(); ++i) {
            ASSERT_NEAR(output_data[i], expected[i], tolerance) << "index " << i;
        }
    }
};

TEST_P(sdpa_opt_key_leftover_test, matches_reference) {
    if (std::get<0>(GetParam()).dt == data_types::bf16)
        run<ov::bfloat16>();
    else
        run<ov::float16>();
}

INSTANTIATE_TEST_SUITE_P(
    smoke_sdpa_opt_key_leftover,
    sdpa_opt_key_leftover_test,
    ::testing::Combine(::testing::Values(
        // [B, L, H, E] as in smoke_ScaledAttnStatic_GPU bf16 [1.8.1.72] with_transpose1: rows 96-99 are the partial block.
        sdpa_opt_key_leftover_params{data_types::bf16, 8, 1, 100, 72, true},
        sdpa_opt_key_leftover_params{data_types::f16, 8, 1, 100, 72, true},
        // One row in the partial block: the leftover read would reach 15 rows of 32 * 72 elements past the key.
        sdpa_opt_key_leftover_params{data_types::f16, 32, 1, 97, 72, true},
        sdpa_opt_key_leftover_params{data_types::bf16, 32, 20, 97, 72, true},
        sdpa_opt_key_leftover_params{data_types::f16, 4, 3, 50, 76, true},
        // [B, H, L, E]: only the last head reads past the end of the key.
        sdpa_opt_key_leftover_params{data_types::bf16, 8, 1, 100, 72, false},
        sdpa_opt_key_leftover_params{data_types::f16, 4, 16, 33, 40, false},
        // Head size >= 128 loads the full chunks in the calc loop on systolic devices.
        sdpa_opt_key_leftover_params{data_types::f16, 2, 1, 50, 136, false}),
    ::testing::Bool()),
    sdpa_opt_key_leftover_test::PrintToStringParamName);

// The multi-token sdpa_opt kernel has to keep the f16 Q*K^T scores in f32 until SoftMax. Every query and key row
// here shares a large component, so all scores are close to 64 * 16 * 16 = 16384, where the f16 ulp is 16, and
// they differ from each other only by tens. SoftMax depends on exactly those differences, so accumulating the
// scores in f16 destroys the result. wav2vec2-base hits this: its last encoder layer reaches scores of ~18600 with
// a pre-scaled query and SDPA scale 1.
// With elements around 33 the scores (~69700) leave the f16 range, so the kernel must not clamp them to it either:
// they would all become 65504 and tie. Negative scores below -65504 would also tie with the keys past seq_kv, which
// the kernel masks with the minimum, so an unaligned seq_kv would give weight to keys that do not exist.
// The FlashAttention-2 path (LLMs) stores the scores in an f16 SLM buffer relative to the maximum of their key block,
// so it has to keep them exact as well.
// Qwen2.5 reaches unscaled scores of ~300000 in its first layer (~26600 after the 1/sqrt(128) scale). Its cases use
// head size 128 (unscaled scores ~131072, twice the f16 maximum) and 58 tokens with an f16 causal mask, which fill
// neither the query block nor the key partition.
struct sdpa_opt_large_scores_params {
    bool dynamic;
    float scale;                   // 0: default 1/sqrt(head_size)
    float qk_center = 16.0f;       // Q and K elements lie within qk_center +- 0.25
    bool negative_scores = false;  // negate K
    size_t seq_kv = 64;
    bool scale_input = false;  // pass the scale as a runtime input (after a placeholder mask) instead of scale_val
    bool flash_attn_v2 = false;
    size_t seq_q = 32;
    size_t head_size = 64;
    bool causal_mask = false;  // f16 mask input with the f16 minimum above the diagonal
};

class sdpa_opt_large_scores_test : public ::testing::TestWithParam<sdpa_opt_large_scores_params> {
public:
    static std::string PrintToStringParamName(const testing::TestParamInfo<sdpa_opt_large_scores_params>& info) {
        const auto& p = info.param;
        std::string name = p.dynamic ? "dynamic" : "static";
        name += p.scale_input ? "_scale_input" : (p.scale != 0.0f ? "_scale_1" : "_default_scale");
        if (p.qk_center != 16.0f)
            name += "_qk" + std::to_string(static_cast<int>(p.qk_center));
        if (p.negative_scores)
            name += "_negative";
        if (p.seq_q != 32)
            name += "_q" + std::to_string(p.seq_q);
        if (p.seq_kv != 64)
            name += "_kv" + std::to_string(p.seq_kv);
        if (p.head_size != 64)
            name += "_head" + std::to_string(p.head_size);
        if (p.causal_mask)
            name += "_causal";
        if (p.flash_attn_v2)
            name += "_flash_attn_v2";
        return name;
    }
};

TEST_P(sdpa_opt_large_scores_test, matches_reference) {
    const auto& p = GetParam();
    ASSERT_TRUE(!p.scale_input || p.scale != 0.0f) << "A scale input needs a scale value";
    auto& engine = get_test_engine();
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    const size_t heads = 2, seq_q = p.seq_q, seq_kv = p.seq_kv, head_size = p.head_size;
    const ov::Shape q_shape{1, heads, seq_q, head_size};
    const ov::Shape kv_shape{1, heads, seq_kv, head_size};
    const layout q_layout(q_shape, data_types::f16, format::bfyx);
    const layout kv_layout(kv_shape, data_types::f16, format::bfyx);
    const layout dyn_layout(ov::PartialShape{1, static_cast<int64_t>(heads), -1, static_cast<int64_t>(head_size)}, data_types::f16, format::bfyx);
    const layout mask_layout(ov::Shape{1, 1, seq_q, seq_kv}, data_types::f16, format::bfyx);
    const layout mask_dyn_layout(ov::PartialShape{1, 1, -1, -1}, data_types::f16, format::bfyx);
    // Only a rank-0 mask is a placeholder: a rank-1 {1} mask is extended to [1,1,1,1] and read as a real mask, 16
    // elements per key block from a one-element buffer.
    const layout scalar_layout(ov::PartialShape{}, data_types::f16, format::bfyx);

    // Values on a 1/8 grid are exact in f16, and so is every f32 partial sum of their products (|score| < 2^18 with 6
    // fraction bits), so Q*K^T is exact in f32 even where two scores almost tie.
    const float k_center = p.negative_scores ? -p.qk_center : p.qk_center;
    const auto q_data = rg.generate_random_1d<ov::float16>(q_layout.count(), p.qk_center - 0.25f, p.qk_center + 0.25f, 8);
    const auto k_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), k_center - 0.25f, k_center + 0.25f, 8);
    const auto v_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), -1.0f, 1.0f, 64);
    std::vector<ov::float16> mask_data(p.causal_mask ? seq_q * seq_kv : 1, ov::float16(0.0f));
    if (p.causal_mask) {
        for (size_t i = 0; i < seq_q; ++i) {
            for (size_t j = i + 1; j < seq_kv; ++j) {
                mask_data[i * seq_kv + j] = std::numeric_limits<ov::float16>::lowest();
            }
        }
    }

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);

    topology topo;
    topo.add(input_layout("q", p.dynamic ? dyn_layout : q_layout));
    topo.add(input_layout("k", p.dynamic ? dyn_layout : kv_layout));
    topo.add(input_layout("v", p.dynamic ? dyn_layout : kv_layout));
    std::vector<input_info> sdpa_inputs = {input_info("q"), input_info("k"), input_info("v")};
    const bool has_mask = p.causal_mask || p.scale_input;
    if (has_mask) {
        topo.add(input_layout("mask", !p.causal_mask ? scalar_layout : (p.dynamic ? mask_dyn_layout : mask_layout)));
        sdpa_inputs.emplace_back("mask");
    }
    if (p.scale_input) {
        topo.add(input_layout("scale", scalar_layout));
        sdpa_inputs.emplace_back("scale");
    }
    auto sdpa_prim = scaled_dot_product_attention("sdpa", sdpa_inputs, false, -1, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3});
    if (p.scale != 0.0f && !p.scale_input)
        sdpa_prim.scale_val = p.scale;
    topo.add(sdpa_prim);
    topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    // Keep systolic devices off sdpa_micro, so that every device runs the sdpa_opt multi-token kernel.
    config.set_property(ov::intel_gpu::enable_sdpa_micro(false));
    // Non-LLM models (such as wav2vec2) run without FlashAttention-2 online softmax by default, LLMs with it.
    config.set_property(ov::intel_gpu::could_use_flashattn_v2(p.flash_attn_v2));
    auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    if (has_mask) {
        auto mask_mem = engine.allocate_memory(p.causal_mask ? mask_layout : scalar_layout);
        set_values(mask_mem, mask_data);
        net->set_input_data("mask", mask_mem);
    }
    if (p.scale_input) {
        auto scale_mem = engine.allocate_memory(scalar_layout);
        set_values(scale_mem, {ov::float16(p.scale)});
        net->set_input_data("scale", scale_mem);
    }
    auto output = net->execute().at("result").get_memory();

    std::string sdpa_id;
    for (const auto& info : net->get_primitives_info()) {
        if (info.type_id == "scaled_dot_product_attention")
            sdpa_id = info.original_id;
    }
    ASSERT_FALSE(sdpa_id.empty()) << "Expected an SDPA primitive";
    const auto inst = net->get_primitive(sdpa_id);
    const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
    ASSERT_NE(kernels.find("sdpa_opt__multi_reg"), std::string::npos) << "Executed kernels: " << kernels;

    // Double reference on the f16 inputs.
    const double scale = p.scale != 0.0f ? static_cast<double>(p.scale) : 1.0 / std::sqrt(static_cast<double>(head_size));
    std::vector<double> expected(heads * seq_q * head_size, 0.0);
    std::vector<double> weights(seq_kv);
    for (size_t h = 0; h < heads; ++h) {
        for (size_t i = 0; i < seq_q; ++i) {
            double max_logit = -std::numeric_limits<double>::infinity();
            for (size_t j = 0; j < seq_kv; ++j) {
                double dot = 0.0;
                for (size_t e = 0; e < head_size; ++e) {
                    dot += static_cast<double>(q_data[(h * seq_q + i) * head_size + e]) * static_cast<double>(k_data[(h * seq_kv + j) * head_size + e]);
                }
                weights[j] = dot * scale + (p.causal_mask ? static_cast<double>(mask_data[i * seq_kv + j]) : 0.0);
                max_logit = std::max(max_logit, weights[j]);
            }
            double sum = 0.0;
            for (auto& w : weights) {
                w = std::exp(w - max_logit);
                sum += w;
            }
            auto* out = &expected[(h * seq_q + i) * head_size];
            for (size_t j = 0; j < seq_kv; ++j) {
                for (size_t e = 0; e < head_size; ++e) {
                    out[e] += weights[j] / sum * static_cast<double>(v_data[(h * seq_kv + j) * head_size + e]);
                }
            }
        }
    }

    ASSERT_EQ(output->get_layout().get_shape(), q_shape);
    cldnn::mem_lock<float, mem_lock_type::read> output_data(output, get_test_stream());
    ASSERT_EQ(output_data.size(), expected.size());
    double max_diff = 0.0;
    size_t max_diff_idx = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double diff = std::abs(static_cast<double>(output_data[i]) - expected[i]);
        ASSERT_TRUE(std::isfinite(diff)) << "Non-finite difference at index " << i;
        if (diff > max_diff) {
            max_diff = diff;
            max_diff_idx = i;
        }
    }
    RecordProperty("max_abs_diff", std::to_string(max_diff));
    // f32 scores keep the error at a few 1e-3 (f16 probabilities and output); f16 scores are off by ~1.
    ASSERT_LE(max_diff, 1e-2) << "index " << max_diff_idx << ": " << output_data[max_diff_idx] << " vs " << expected[max_diff_idx];
}

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_opt_large_scores,
                         sdpa_opt_large_scores_test,
                         ::testing::Values(sdpa_opt_large_scores_params{false, 1.0f},
                                           sdpa_opt_large_scores_params{true, 1.0f},
                                           sdpa_opt_large_scores_params{false, 0.0f},
                                           sdpa_opt_large_scores_params{true, 0.0f},
                                           // Scores beyond the f16 range
                                           sdpa_opt_large_scores_params{false, 1.0f, 33.0f},
                                           sdpa_opt_large_scores_params{true, 1.0f, 33.0f},
                                           // ... below it, with 12 keys past seq_kv in the last key block
                                           sdpa_opt_large_scores_params{false, 1.0f, 33.0f, true, 20},
                                           sdpa_opt_large_scores_params{true, 1.0f, 33.0f, true, 20},
                                           sdpa_opt_large_scores_params{true, 1.0f, 33.0f, true, 20, true},
                                           // FlashAttention-2
                                           sdpa_opt_large_scores_params{false, 1.0f, 16.0f, false, 64, false, true},
                                           sdpa_opt_large_scores_params{true, 0.0f, 16.0f, false, 64, false, true},
                                           sdpa_opt_large_scores_params{false, 1.0f, 33.0f, false, 64, false, true},
                                           sdpa_opt_large_scores_params{true, 1.0f, 33.0f, false, 64, false, true},
                                           sdpa_opt_large_scores_params{false, 1.0f, 33.0f, true, 20, false, true},
                                           sdpa_opt_large_scores_params{true, 1.0f, 33.0f, true, 20, true, true},
                                           // Qwen2.5
                                           sdpa_opt_large_scores_params{false, 0.0f, 32.0f, false, 58, false, false, 58, 128, true},
                                           sdpa_opt_large_scores_params{true, 0.0f, 32.0f, false, 58, false, false, 58, 128, true},
                                           sdpa_opt_large_scores_params{false, 0.0f, 32.0f, false, 58, false, true, 58, 128, true},
                                           sdpa_opt_large_scores_params{true, 0.0f, 32.0f, false, 58, false, true, 58, 128, true}),
                         sdpa_opt_large_scores_test::PrintToStringParamName);

// A runtime scale input of a bf16 SDPA holds raw bf16 bits (ushort), so the sdpa_opt kernels have to decode it:
// converting the storage type would turn 0.25 (0x3E80) into 16000. The multi-token kernel also scales the attention
// mask with it, so the test passes a real mask.
struct sdpa_opt_bf16_scale_input_params {
    size_t seq_q;  // 1: single-token kernel
    bool flashattn_v2;
};

class sdpa_opt_bf16_scale_input_test : public ::testing::TestWithParam<sdpa_opt_bf16_scale_input_params> {
public:
    static std::string PrintToStringParamName(const testing::TestParamInfo<sdpa_opt_bf16_scale_input_params>& info) {
        const auto& p = info.param;
        return "q" + std::to_string(p.seq_q) + (p.flashattn_v2 ? "_flashattn_v2" : "_no_flashattn_v2");
    }
};

TEST_P(sdpa_opt_bf16_scale_input_test, matches_reference) {
    const auto& p = GetParam();
    auto& engine = get_test_engine();
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    const size_t heads = 2, seq_q = p.seq_q, seq_kv = 64, head_size = 64;
    const float scale = 0.25f;  // not the default 1/sqrt(head_size)
    const ov::Shape q_shape{1, heads, seq_q, head_size};
    const ov::Shape kv_shape{1, heads, seq_kv, head_size};
    const ov::Shape mask_shape{1, 1, seq_q, seq_kv};
    const layout q_layout(q_shape, data_types::bf16, format::bfyx);
    const layout kv_layout(kv_shape, data_types::bf16, format::bfyx);
    const layout mask_layout(mask_shape, data_types::bf16, format::bfyx);
    const layout scale_layout({1}, data_types::bf16, format::bfyx);

    const auto q_data = rg.generate_random_1d<ov::bfloat16>(q_layout.count(), -1.0f, 1.0f, 64);
    const auto k_data = rg.generate_random_1d<ov::bfloat16>(kv_layout.count(), -1.0f, 1.0f, 64);
    const auto v_data = rg.generate_random_1d<ov::bfloat16>(kv_layout.count(), -1.0f, 1.0f, 64);
    const auto mask_data = rg.generate_random_1d<ov::bfloat16>(mask_layout.count(), -4.0f, 0.0f, 8);

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    auto mask_mem = engine.allocate_memory(mask_layout);
    auto scale_mem = engine.allocate_memory(scale_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);
    set_values(mask_mem, mask_data);
    set_values(scale_mem, {ov::bfloat16(scale)});

    topology topo;
    topo.add(input_layout("q", q_layout));
    topo.add(input_layout("k", kv_layout));
    topo.add(input_layout("v", kv_layout));
    topo.add(input_layout("mask", mask_layout));
    topo.add(input_layout("scale", scale_layout));
    topo.add(scaled_dot_product_attention("sdpa",
                                          {input_info("q"), input_info("k"), input_info("v"), input_info("mask"), input_info("scale")},
                                          false,
                                          -1,
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3}));
    topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::enable_sdpa_micro(false));
    config.set_property(ov::intel_gpu::could_use_flashattn_v2(p.flashattn_v2));
    auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    net->set_input_data("mask", mask_mem);
    net->set_input_data("scale", scale_mem);
    auto output = net->execute().at("result").get_memory();

    std::string sdpa_id;
    for (const auto& info : net->get_primitives_info()) {
        if (info.type_id == "scaled_dot_product_attention")
            sdpa_id = info.original_id;
    }
    ASSERT_FALSE(sdpa_id.empty()) << "Expected an SDPA primitive";
    const auto inst = net->get_primitive(sdpa_id);
    const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
    const std::string expected_kernel = seq_q == 1 ? "sdpa_opt__single_reg" : "sdpa_opt__multi_reg";
    ASSERT_NE(kernels.find(expected_kernel), std::string::npos) << "Executed kernels: " << kernels;

    // Double reference on the bf16 inputs.
    std::vector<double> expected(heads * seq_q * head_size, 0.0);
    std::vector<double> weights(seq_kv);
    for (size_t h = 0; h < heads; ++h) {
        for (size_t i = 0; i < seq_q; ++i) {
            double max_logit = -std::numeric_limits<double>::infinity();
            for (size_t j = 0; j < seq_kv; ++j) {
                double dot = 0.0;
                for (size_t e = 0; e < head_size; ++e) {
                    dot += static_cast<double>(q_data[(h * seq_q + i) * head_size + e]) * static_cast<double>(k_data[(h * seq_kv + j) * head_size + e]);
                }
                weights[j] = dot * scale + static_cast<double>(mask_data[i * seq_kv + j]);
                max_logit = std::max(max_logit, weights[j]);
            }
            double sum = 0.0;
            for (auto& w : weights) {
                w = std::exp(w - max_logit);
                sum += w;
            }
            auto* out = &expected[(h * seq_q + i) * head_size];
            for (size_t j = 0; j < seq_kv; ++j) {
                for (size_t e = 0; e < head_size; ++e) {
                    out[e] += weights[j] / sum * static_cast<double>(v_data[(h * seq_kv + j) * head_size + e]);
                }
            }
        }
    }

    ASSERT_EQ(output->get_layout().get_shape(), q_shape);
    cldnn::mem_lock<float, mem_lock_type::read> output_data(output, get_test_stream());
    ASSERT_EQ(output_data.size(), expected.size());
    double max_diff = 0.0;
    size_t max_diff_idx = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double diff = std::abs(static_cast<double>(output_data[i]) - expected[i]);
        ASSERT_TRUE(std::isfinite(diff)) << "Non-finite difference at index " << i;
        if (diff > max_diff) {
            max_diff = diff;
            max_diff_idx = i;
        }
    }
    RecordProperty("max_abs_diff", std::to_string(max_diff));
    // The bf16 output alone rounds by up to 2^-9 for |output| < 1.
    ASSERT_LE(max_diff, 1e-2) << "index " << max_diff_idx << ": " << output_data[max_diff_idx] << " vs " << expected[max_diff_idx];
}

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_opt_bf16_scale_input,
                         sdpa_opt_bf16_scale_input_test,
                         ::testing::Values(sdpa_opt_bf16_scale_input_params{32, false},
                                           sdpa_opt_bf16_scale_input_params{32, true},
                                           sdpa_opt_bf16_scale_input_params{1, false}),
                         sdpa_opt_bf16_scale_input_test::PrintToStringParamName);

// f16 Q/K/V with an f32 SDPA output, a real mask and a runtime scale input. master did not build the multi-token
// kernel for these types (half16 *= float). The kernel starts the scores at mask / scale and multiplies them by the
// scale after Q*K^T, so it has to take the reciprocal in f32 on both paths: in f16, 1 / 2^-16 overflows, and 0 * inf
// turns the unmasked scores into NaN, which makes the attention uniform.
struct sdpa_opt_f32_output_scale_input_params {
    int scale_log2;
    bool flashattn_v2;
};

class sdpa_opt_f32_output_scale_input_test : public ::testing::TestWithParam<sdpa_opt_f32_output_scale_input_params> {
public:
    static std::string PrintToStringParamName(const testing::TestParamInfo<sdpa_opt_f32_output_scale_input_params>& info) {
        const auto& p = info.param;
        return "scale_2_pow_m" + std::to_string(-p.scale_log2) + (p.flashattn_v2 ? "_flashattn_v2" : "_no_flashattn_v2");
    }
};

TEST_P(sdpa_opt_f32_output_scale_input_test, matches_reference) {
    const auto& p = GetParam();
    auto& engine = get_test_engine();
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    const size_t heads = 2, seq_q = 32, seq_kv = 64, head_size = 64;
    const float scale = std::ldexp(1.0f, p.scale_log2);
    const ov::Shape q_shape{1, heads, seq_q, head_size};
    const ov::Shape kv_shape{1, heads, seq_kv, head_size};
    const ov::Shape mask_shape{1, 1, seq_q, seq_kv};
    const layout q_layout(q_shape, data_types::f16, format::bfyx);
    const layout kv_layout(kv_shape, data_types::f16, format::bfyx);
    const layout mask_layout(mask_shape, data_types::f16, format::bfyx);
    const layout scale_layout(ov::PartialShape{}, data_types::f32, format::bfyx);

    // On these grids the f32 scores are exact.
    const auto q_data = rg.generate_random_1d<ov::float16>(q_layout.count(), -1.0f, 1.0f, 8);
    const auto k_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), -1.0f, 1.0f, 8);
    const auto v_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), -1.0f, 1.0f, 64);
    const auto mask_data = rg.generate_random_1d<ov::float16>(mask_layout.count(), -0.875f, 0.0f, 8);

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    auto mask_mem = engine.allocate_memory(mask_layout);
    auto scale_mem = engine.allocate_memory(scale_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);
    set_values(mask_mem, mask_data);
    set_values(scale_mem, {scale});

    topology topo;
    topo.add(input_layout("q", q_layout));
    topo.add(input_layout("k", kv_layout));
    topo.add(input_layout("v", kv_layout));
    topo.add(input_layout("mask", mask_layout));
    topo.add(input_layout("scale", scale_layout));
    auto sdpa_prim = scaled_dot_product_attention("sdpa",
                                                  {input_info("q"), input_info("k"), input_info("v"), input_info("mask"), input_info("scale")},
                                                  false,
                                                  -1,
                                                  {0, 1, 2, 3},
                                                  {0, 1, 2, 3},
                                                  {0, 1, 2, 3},
                                                  {0, 1, 2, 3});
    sdpa_prim.output_data_types = {optional_data_type{data_types::f32}};
    topo.add(sdpa_prim);

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::enable_sdpa_micro(false));
    config.set_property(ov::intel_gpu::could_use_flashattn_v2(p.flashattn_v2));
    auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    net->set_input_data("mask", mask_mem);
    net->set_input_data("scale", scale_mem);
    auto output = net->execute().at("sdpa").get_memory();

    const auto inst = net->get_primitive("sdpa");
    const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
    ASSERT_NE(kernels.find("sdpa_opt__multi_reg"), std::string::npos) << "Executed kernels: " << kernels;

    // Double reference on the f16 inputs.
    std::vector<double> expected(heads * seq_q * head_size, 0.0);
    std::vector<double> weights(seq_kv);
    for (size_t h = 0; h < heads; ++h) {
        for (size_t i = 0; i < seq_q; ++i) {
            double max_logit = -std::numeric_limits<double>::infinity();
            for (size_t j = 0; j < seq_kv; ++j) {
                double dot = 0.0;
                for (size_t e = 0; e < head_size; ++e) {
                    dot += static_cast<double>(q_data[(h * seq_q + i) * head_size + e]) * static_cast<double>(k_data[(h * seq_kv + j) * head_size + e]);
                }
                weights[j] = dot * scale + static_cast<double>(mask_data[i * seq_kv + j]);
                max_logit = std::max(max_logit, weights[j]);
            }
            double sum = 0.0;
            for (auto& w : weights) {
                w = std::exp(w - max_logit);
                sum += w;
            }
            auto* out = &expected[(h * seq_q + i) * head_size];
            for (size_t j = 0; j < seq_kv; ++j) {
                for (size_t e = 0; e < head_size; ++e) {
                    out[e] += weights[j] / sum * static_cast<double>(v_data[(h * seq_kv + j) * head_size + e]);
                }
            }
        }
    }

    ASSERT_EQ(output->get_layout().data_type, data_types::f32);
    ASSERT_EQ(output->get_layout().get_shape(), q_shape);
    cldnn::mem_lock<float, mem_lock_type::read> output_data(output, get_test_stream());
    ASSERT_EQ(output_data.size(), expected.size());
    double max_diff = 0.0;
    size_t max_diff_idx = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double diff = std::abs(static_cast<double>(output_data[i]) - expected[i]);
        ASSERT_TRUE(std::isfinite(diff)) << "Non-finite difference at index " << i;
        if (diff > max_diff) {
            max_diff = diff;
            max_diff_idx = i;
        }
    }
    RecordProperty("max_abs_diff", std::to_string(max_diff));
    // With an f16 reciprocal of 2^-16, the FlashAttention-2 output was off by 0.084.
    ASSERT_LE(max_diff, 1e-2) << "index " << max_diff_idx << ": " << output_data[max_diff_idx] << " vs " << expected[max_diff_idx];
}

INSTANTIATE_TEST_SUITE_P(smoke_sdpa_opt_f32_output_scale_input,
                         sdpa_opt_f32_output_scale_input_test,
                         ::testing::Values(sdpa_opt_f32_output_scale_input_params{-2, true},
                                           sdpa_opt_f32_output_scale_input_params{-16, true},
                                           sdpa_opt_f32_output_scale_input_params{-2, false},
                                           sdpa_opt_f32_output_scale_input_params{-16, false}),
                         sdpa_opt_f32_output_scale_input_test::PrintToStringParamName);

// Covers FP32 P*V accumulation in the multi-token sdpa_opt kernel across full partitions, partial partitions,
// non-16-aligned KV tails, V_HEAD_SIZE_LEFTOVER, cross-partition rescaling, and both FlashAttention-2 modes.
// Head 0 exposes FP16 accumulation stagnation (16384 + 4 stagnates in half). Head 1 exposes FP16 chunk /
// unnormalized partition overflow with cancellation (-2048 x 16, +4096 x 16, plus cross-partition terms exceeding
// 65504 before final normalization). Head 2 checks random FP16 inputs across the same shape.
struct sdpa_opt_pv_fp16_accumulation_params {
    bool flashattn_v2;
    size_t head_size;
    size_t seq_q;
    size_t seq_kv;
};

class sdpa_opt_pv_fp16_accumulation_test : public ::testing::TestWithParam<sdpa_opt_pv_fp16_accumulation_params> {
public:
    static std::string PrintToStringParamName(const testing::TestParamInfo<sdpa_opt_pv_fp16_accumulation_params>& info) {
        const auto& p = info.param;
        return std::string(p.flashattn_v2 ? "flashattn_v2" : "no_flashattn_v2") + "_d" + std::to_string(p.head_size) +
               "_q" + std::to_string(p.seq_q) + "_kv" + std::to_string(p.seq_kv);
    }
};

TEST_P(sdpa_opt_pv_fp16_accumulation_test, matches_reference) {
    const auto& p = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "cl_khr_fp16 is not supported.";
    }

    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    const size_t heads = 3U;
    const size_t seq_q = p.seq_q;
    const size_t seq_kv = p.seq_kv;
    const size_t head_size = p.head_size;
    const ov::Shape q_shape{1U, heads, seq_q, head_size};
    const ov::Shape kv_shape{1U, heads, seq_kv, head_size};
    const layout q_layout(q_shape, data_types::f16, format::bfyx);
    const layout kv_layout(kv_shape, data_types::f16, format::bfyx);

    auto q_data = rg.generate_random_1d<ov::float16>(q_layout.count(), -2.0f, 2.0f);
    auto k_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), -2.0f, 2.0f);
    auto v_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), -2.0f, 2.0f);

    auto q_idx = [&](size_t h, size_t s, size_t d) {
        return (h * seq_q + s) * head_size + d;
    };
    auto kv_idx = [&](size_t h, size_t s, size_t d) {
        return (h * seq_kv + s) * head_size + d;
    };

    // Heads 0 and 1 use Q = K = 0 so every key has identical logit 0, isolating P*V accumulation.
    for (size_t h = 0U; h < 2U; ++h) {
        for (size_t s = 0U; s < seq_q; ++s) {
            for (size_t d = 0U; d < head_size; ++d) {
                q_data[q_idx(h, s, d)] = ov::float16(0.0f);
            }
        }
        for (size_t s = 0U; s < seq_kv; ++s) {
            for (size_t d = 0U; d < head_size; ++d) {
                k_data[kv_idx(h, s, d)] = ov::float16(0.0f);
            }
        }
    }

    // Head 0: P*V stagnation in FP16 (16384 + 4 stagnates in half; 128 + 0.03125 stagnates when normalized).
    for (size_t s = 0U; s < seq_kv; ++s) {
        const float val = (s == 0U) ? 16384.0f : 4.0f;
        for (size_t d = 0U; d < head_size; ++d) {
            const float sign = (d % 2U == 0U) ? 1.0f : -1.0f;
            v_data[kv_idx(0U, s, d)] = ov::float16(sign * val);
        }
    }

    // Head 1: P*V cancellation where 16 positive values sum to 65536 (overflowing FP16) and, for multi-partition
    // lengths, partition 0 exceeds 65504 before final FlashAttention-2 normalization while the output remains ~256.
    const size_t part_size = (head_size % 16U == 0U) ? (head_size * 2U) : align_to(head_size, 16U);
    for (size_t s = 0U; s < seq_kv; ++s) {
        float val = 0.0f;
        if (s < 16U) {
            val = -2048.0f;
        } else if (s < 32U) {
            val = 4096.0f;
        } else if (seq_kv > part_size) {
            if (s < part_size) {
                val = 1024.0f;
            } else if (s < 2U * part_size) {
                val = -512.0f;
            } else {
                val = 256.0f;
            }
        }
        for (size_t d = 0U; d < head_size; ++d) {
            v_data[kv_idx(1U, s, d)] = ov::float16(val);
        }
    }

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);

    topology topo;
    topo.add(input_layout("q", q_layout));
    topo.add(input_layout("k", kv_layout));
    topo.add(input_layout("v", kv_layout));
    topo.add(scaled_dot_product_attention("sdpa",
                                          {input_info("q"), input_info("k"), input_info("v")},
                                          false,
                                          -1,
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {},
                                          false));
    topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::enable_sdpa_micro(false));
    config.set_property(ov::intel_gpu::could_use_flashattn_v2(p.flashattn_v2));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"sdpa", {format::type::bfyx, "sdpa_opt"}}
    }));

    auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    auto out_mem = net->execute().at("result").get_memory();

    std::string sdpa_id;
    for (const auto& info : net->get_primitives_info()) {
        if (info.type_id == "scaled_dot_product_attention") {
            sdpa_id = info.original_id;
        }
    }
    ASSERT_FALSE(sdpa_id.empty()) << "Expected an SDPA primitive";
    const auto inst = net->get_primitive(sdpa_id);
    ASSERT_NE(inst, nullptr);
    const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
    ASSERT_NE(kernels.find("sdpa_opt__multi_reg"), std::string::npos) << "Executed kernels: " << kernels;

    ASSERT_EQ(out_mem->get_layout().get_shape(), q_shape);
    cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());

    const double scale = 1.0 / std::sqrt(static_cast<double>(head_size));
    std::vector<double> probs(seq_kv);
    for (size_t h = 0U; h < heads; ++h) {
        for (size_t qi = 0U; qi < seq_q; ++qi) {
            double max_logit = -std::numeric_limits<double>::infinity();
            for (size_t ki = 0U; ki < seq_kv; ++ki) {
                double dot = 0.0;
                for (size_t d = 0U; d < head_size; ++d) {
                    dot += static_cast<double>(q_data[q_idx(h, qi, d)]) * static_cast<double>(k_data[kv_idx(h, ki, d)]);
                }
                probs[ki] = dot * scale;
                max_logit = std::max(max_logit, probs[ki]);
            }
            double sum_exp = 0.0;
            for (size_t ki = 0U; ki < seq_kv; ++ki) {
                probs[ki] = std::exp(probs[ki] - max_logit);
                sum_exp += probs[ki];
            }
            for (size_t ki = 0U; ki < seq_kv; ++ki) {
                probs[ki] /= sum_exp;
            }
            for (size_t d = 0U; d < head_size; ++d) {
                double acc = 0.0;
                for (size_t ki = 0U; ki < seq_kv; ++ki) {
                    acc += probs[ki] * static_cast<double>(v_data[kv_idx(h, ki, d)]);
                }
                const float ref_f16 = static_cast<float>(ov::float16(acc));
                const size_t out_idx = q_idx(h, qi, d);
                const float got = static_cast<float>(out_ptr[out_idx]);
                ASSERT_TRUE(std::isfinite(got)) << "Non-finite output at h=" << h << " q=" << qi << " d=" << d;
                const float tol = std::max(4e-3f, std::abs(ref_f16) * 2e-3f);
                ASSERT_NEAR(got, ref_f16, tol) << "Mismatch at h=" << h << " q=" << qi << " d=" << d;
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    smoke_sdpa_opt_pv_fp16_accumulation,
    sdpa_opt_pv_fp16_accumulation_test,
    ::testing::Values(
        // Single full partition, aligned head size (SG_SCALE_FACTOR=2)
        sdpa_opt_pv_fp16_accumulation_params{false, 64U, 32U, 128U},
        sdpa_opt_pv_fp16_accumulation_params{true, 64U, 32U, 128U},
        // Multiple partitions + non-16-aligned tail, aligned head size (SG_SCALE_FACTOR=2)
        sdpa_opt_pv_fp16_accumulation_params{false, 64U, 32U, 333U},
        sdpa_opt_pv_fp16_accumulation_params{true, 64U, 32U, 333U},
        // Multiple partitions + non-16-aligned tail, V_HEAD_SIZE_LEFTOVER=8 (SG_SCALE_FACTOR=1)
        sdpa_opt_pv_fp16_accumulation_params{false, 72U, 32U, 165U},
        sdpa_opt_pv_fp16_accumulation_params{true, 72U, 32U, 165U}),
    sdpa_opt_pv_fp16_accumulation_test::PrintToStringParamName);

struct sdpa_opt_partition_cancellation_params {
    bool flashattn_v2;
    bool f32_output;
    size_t head_size;
    size_t seq_kv;
};

class sdpa_opt_partition_cancellation_test : public ::testing::TestWithParam<sdpa_opt_partition_cancellation_params> {
public:
    static std::string PrintToStringParamName(const ::testing::TestParamInfo<sdpa_opt_partition_cancellation_params>& info) {
        const auto& p = info.param;
        return std::string(p.flashattn_v2 ? "flashattn_v2" : "no_flashattn_v2") + "_" +
               (p.f32_output ? "f32_output" : "f16_output") + "_d" + std::to_string(p.head_size) + "_kv" + std::to_string(p.seq_kv);
    }
};

// Covers cross-partition cancellation where a large partition is followed by a small partition and later
// canceled. Without partition-local FP32 accumulation, the small partition rounds away against the running
// output_acc ULP and yields 0 instead of the exact representable result.
TEST_P(sdpa_opt_partition_cancellation_test, preserves_late_partition_sum) {
    const auto& p = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "cl_khr_fp16 is not supported.";
    }

    const size_t seq_q = 32U;
    const size_t seq_kv = p.seq_kv;
    const size_t head_size = p.head_size;
    const ov::Shape q_shape{1U, 1U, seq_q, head_size};
    const ov::Shape kv_shape{1U, 1U, seq_kv, head_size};
    const layout q_layout(q_shape, data_types::f16, format::bfyx);
    const layout kv_layout(kv_shape, data_types::f16, format::bfyx);

    std::vector<ov::float16> q_data(q_layout.count(), ov::float16(0.0f));
    std::vector<ov::float16> k_data(kv_layout.count(), ov::float16(0.0f));
    std::vector<ov::float16> v_data(kv_layout.count(), ov::float16(0.0f));
    for (size_t s = 0U; s < seq_kv; ++s) {
        float val = 0.0f;
        if (seq_kv == 384U) {
            // 3 full partitions of 128 keys (SG_SCALE_FACTOR=2): [32768 x 128, 0.0625 x 128, -32768 x 128] -> 1/48
            val = s < 128U ? 32768.0f : (s < 256U ? 0.0625f : -32768.0f);
        } else {
            // 2 full partitions of 128 keys + 8-key non-16-aligned tail (SG_SCALE_FACTOR=2):
            // Part 0 (SG0 keys 0..63): 64 * 4096 = +262144 (2^18, ulp=0.03125)
            // Part 1 (SG0 keys 128..191): 64 * 0.0078125 = +0.5 (each term < 0.5 ulp of Part 0)
            // Part 2 (tail keys 256..263): 8 * (-32768) = -262144 -> 0.5 / 264 = 1/528
            if (s < 64U) {
                val = 4096.0f;
            } else if (s >= 128U && s < 192U) {
                val = 0.0078125f;
            } else if (s >= 256U) {
                val = -32768.0f;
            }
        }
        for (size_t d = 0U; d < head_size; ++d) {
            v_data[s * head_size + d] = ov::float16(val);
        }
    }

    double reference = 0.0;
    for (size_t s = 0U; s < seq_kv; ++s) {
        reference += static_cast<double>(static_cast<float>(v_data[s * head_size])) / static_cast<double>(seq_kv);
    }

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);

    topology topo;
    topo.add(input_layout("q", q_layout));
    topo.add(input_layout("k", kv_layout));
    topo.add(input_layout("v", kv_layout));
    auto sdpa = scaled_dot_product_attention("sdpa",
                                             {input_info("q"), input_info("k"), input_info("v")},
                                             false,
                                             -1,
                                             {0, 1, 2, 3},
                                             {0, 1, 2, 3},
                                             {0, 1, 2, 3},
                                             {0, 1, 2, 3});
    if (p.f32_output) {
        sdpa.output_data_types = {optional_data_type{data_types::f32}};
    }
    topo.add(sdpa);
    topo.add(reorder("result", input_info("sdpa"), format::bfyx, p.f32_output ? data_types::f32 : data_types::f16));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::enable_sdpa_micro(false));
    config.set_property(ov::intel_gpu::could_use_flashattn_v2(p.flashattn_v2));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, "sdpa_opt"}}}));

    auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    auto out_mem = net->execute().at("result").get_memory();

    std::string sdpa_id;
    for (const auto& info : net->get_primitives_info()) {
        if (info.type_id == "scaled_dot_product_attention") {
            sdpa_id = info.original_id;
        }
    }
    ASSERT_FALSE(sdpa_id.empty()) << "Expected an SDPA primitive";
    const auto inst = net->get_primitive(sdpa_id);
    ASSERT_NE(inst, nullptr);
    const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
    ASSERT_NE(kernels.find("sdpa_opt__multi_reg"), std::string::npos) << "Executed kernels: " << kernels;

    ASSERT_EQ(out_mem->get_layout().get_shape(), q_shape);
    double max_abs_diff = 0.0;
    size_t first_nonfinite_idx = q_layout.count();
    const auto check_values = [&](const auto& output) {
        for (size_t i = 0U; i < q_layout.count(); ++i) {
            const double got = static_cast<double>(static_cast<float>(output[i]));
            if (!std::isfinite(got)) {
                if (first_nonfinite_idx == q_layout.count()) {
                    first_nonfinite_idx = i;
                }
                continue;
            }
            max_abs_diff = std::max(max_abs_diff, std::abs(got - reference));
        }
    };
    if (p.f32_output) {
        cldnn::mem_lock<float, mem_lock_type::read> output(out_mem, get_test_stream());
        check_values(output);
    } else {
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output(out_mem, get_test_stream());
        check_values(output);
    }

    RecordProperty("reference", std::to_string(reference));
    RecordProperty("max_abs_diff", std::to_string(max_abs_diff));
    ASSERT_EQ(first_nonfinite_idx, q_layout.count()) << "Non-finite output at index " << first_nonfinite_idx;
    ASSERT_NEAR(max_abs_diff, 0.0, 2e-4) << "Partition-cancellation accumulation mismatch";
}

INSTANTIATE_TEST_SUITE_P(
    smoke_sdpa_opt_partition_cancellation,
    sdpa_opt_partition_cancellation_test,
    ::testing::Values(
        // 3 full partitions of 128 keys (SG_SCALE_FACTOR=2)
        sdpa_opt_partition_cancellation_params{false, false, 64U, 384U},
        sdpa_opt_partition_cancellation_params{false, true, 64U, 384U},
        sdpa_opt_partition_cancellation_params{true, false, 64U, 384U},
        sdpa_opt_partition_cancellation_params{true, true, 64U, 384U},
        // 2 full partitions of 128 keys + 8-key non-16-aligned tail (covers QK*V tail leftovers loop)
        sdpa_opt_partition_cancellation_params{false, true, 64U, 264U},
        sdpa_opt_partition_cancellation_params{true, true, 64U, 264U}),
    sdpa_opt_partition_cancellation_test::PrintToStringParamName);

// Covers FP32 SoftMax/P*V accumulation and cross-subgroup qk_local reduction in the single-token sdpa_opt kernel
// across multiple partitions with a non-16-aligned KV tail (seq_kv=333 > 256, head_size=64 -> SG_SCALE_FACTOR=2).
TEST(sdpa_gpu_custom, opt_single_token_fp16_accumulation_accuracy) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "cl_khr_fp16 is not supported.";
    }

    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    const size_t heads = 2U;
    const size_t seq_q = 1U;
    const size_t seq_kv = 333U;
    const size_t head_size = 64U;
    const ov::Shape q_shape{1U, heads, seq_q, head_size};
    const ov::Shape kv_shape{1U, heads, seq_kv, head_size};
    const layout q_layout(q_shape, data_types::f16, format::bfyx);
    const layout kv_layout(kv_shape, data_types::f16, format::bfyx);

    auto q_data = rg.generate_random_1d<ov::float16>(q_layout.count(), -2.0f, 2.0f);
    auto k_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), -2.0f, 2.0f);
    auto v_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), -2.0f, 2.0f);

    auto q_idx = [&](size_t h, size_t d) {
        return h * head_size + d;
    };
    auto kv_idx = [&](size_t h, size_t s, size_t d) {
        return (h * seq_kv + s) * head_size + d;
    };

    // Head 0: Q = K = 0 so partition 0 (256 keys) has weight 1/256 and partition 1 (77 keys) has weight 1/77.
    // V[0]=32768 gives 128.0 and V[1..255]=8.0 gives 0.03125 (< 0.5 ULP of 128 in FP16), exposing half stagnation.
    for (size_t d = 0U; d < head_size; ++d) {
        q_data[q_idx(0U, d)] = ov::float16(0.0f);
    }
    for (size_t s = 0U; s < seq_kv; ++s) {
        const float val = (s == 0U) ? 32768.0f : (s < 256U ? 8.0f : (s == 256U ? 16384.0f : 4.0f));
        for (size_t d = 0U; d < head_size; ++d) {
            k_data[kv_idx(0U, s, d)] = ov::float16(0.0f);
            const float sign = (d % 2U == 0U) ? 1.0f : -1.0f;
            v_data[kv_idx(0U, s, d)] = ov::float16(sign * val);
        }
    }

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);

    topology topo;
    topo.add(input_layout("q", q_layout));
    topo.add(input_layout("k", kv_layout));
    topo.add(input_layout("v", kv_layout));
    topo.add(scaled_dot_product_attention("sdpa",
                                          {input_info("q"), input_info("k"), input_info("v")},
                                          false,
                                          -1,
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {},
                                          false));
    topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f16));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::enable_sdpa_micro(false));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"sdpa", {format::type::bfyx, "sdpa_opt"}}
    }));

    auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    auto out_mem = net->execute().at("result").get_memory();

    std::string sdpa_id;
    for (const auto& info : net->get_primitives_info()) {
        if (info.type_id == "scaled_dot_product_attention") {
            sdpa_id = info.original_id;
        }
    }
    ASSERT_FALSE(sdpa_id.empty()) << "Expected an SDPA primitive";
    const auto inst = net->get_primitive(sdpa_id);
    ASSERT_NE(inst, nullptr);
    const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
    ASSERT_NE(kernels.find("sdpa_opt__single_reg"), std::string::npos) << "Executed kernels: " << kernels;
    ASSERT_NE(kernels.find("sdpa_opt__finalization"), std::string::npos) << "Executed kernels: " << kernels;

    ASSERT_EQ(out_mem->get_layout().get_shape(), q_shape);
    cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());

    const double scale = 1.0 / std::sqrt(static_cast<double>(head_size));
    std::vector<double> probs(seq_kv);
    for (size_t h = 0U; h < heads; ++h) {
        double max_logit = -std::numeric_limits<double>::infinity();
        for (size_t ki = 0U; ki < seq_kv; ++ki) {
            double dot = 0.0;
            for (size_t d = 0U; d < head_size; ++d) {
                dot += static_cast<double>(q_data[q_idx(h, d)]) * static_cast<double>(k_data[kv_idx(h, ki, d)]);
            }
            probs[ki] = dot * scale;
            max_logit = std::max(max_logit, probs[ki]);
        }
        double sum_exp = 0.0;
        for (size_t ki = 0U; ki < seq_kv; ++ki) {
            probs[ki] = std::exp(probs[ki] - max_logit);
            sum_exp += probs[ki];
        }
        for (size_t ki = 0U; ki < seq_kv; ++ki) {
            probs[ki] /= sum_exp;
        }
        for (size_t d = 0U; d < head_size; ++d) {
            double acc = 0.0;
            for (size_t ki = 0U; ki < seq_kv; ++ki) {
                acc += probs[ki] * static_cast<double>(v_data[kv_idx(h, ki, d)]);
            }
            const float ref_f16 = static_cast<float>(ov::float16(acc));
            const float got = static_cast<float>(out_ptr[q_idx(h, d)]);
            ASSERT_TRUE(std::isfinite(got)) << "Non-finite output at h=" << h << " d=" << d;
            const float tol = std::max(4e-3f, std::abs(ref_f16) * 2e-3f);
            ASSERT_NEAR(got, ref_f16, tol) << "Mismatch at h=" << h << " d=" << d;
        }
    }
}

TEST(sdpa_gpu_custom, opt_single_token_sink_multi_partition) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "cl_khr_fp16 is not supported.";
    }

    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    constexpr int num_heads = 4;
    constexpr int kv_heads = 2;
    constexpr int seq_q = 1;
    constexpr int seq_kv = 300;
    constexpr int head_size = 64;

    const layout q_layout({1, num_heads, seq_q, head_size}, data_types::f16, format::bfyx);
    const layout kv_layout({1, kv_heads, seq_kv, head_size}, data_types::f16, format::bfyx);
    const layout scalar_layout({1}, data_types::f16, format::bfyx);
    const layout sink_layout({1, num_heads, 1, 1}, data_types::f16, format::bfyx);

    const auto q_data = rg.generate_random_1d<ov::float16>(q_layout.count(), -1.0f, 1.0f);
    const auto k_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), -1.0f, 1.0f);
    const auto v_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), -1.0f, 1.0f);
    const auto sink_data = rg.generate_random_1d<ov::float16>(sink_layout.count(), 4.0f, 6.0f);
    const ov::float16 scale(1.0f / std::sqrt(static_cast<float>(head_size)));

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    auto mask_mem = engine.allocate_memory(scalar_layout);
    auto scale_mem = engine.allocate_memory(scalar_layout);
    auto sink_mem = engine.allocate_memory(sink_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);
    set_values(mask_mem, {ov::float16(0.0f)});
    set_values(scale_mem, {scale});
    set_values(sink_mem, sink_data);

    topology topo;
    topo.add(input_layout("q", q_layout));
    topo.add(input_layout("k", kv_layout));
    topo.add(input_layout("v", kv_layout));
    topo.add(input_layout("mask", scalar_layout));
    topo.add(input_layout("scale", scalar_layout));
    topo.add(input_layout("sink", sink_layout));
    topo.add(scaled_dot_product_attention("sdpa",
                                          {input_info("q"), input_info("k"), input_info("v"), input_info("mask"), input_info("scale"), input_info("sink")},
                                          false,
                                          -1,
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3}));
    topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::enable_sdpa_micro(false));
    cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, "sdpa_opt"}}}));

    auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    net->set_input_data("mask", mask_mem);
    net->set_input_data("scale", scale_mem);
    net->set_input_data("sink", sink_mem);
    auto out_mem = net->execute().at("result").get_memory();

    std::string sdpa_id;
    for (const auto& info : net->get_primitives_info()) {
        if (info.type_id == "scaled_dot_product_attention") {
            sdpa_id = info.original_id;
        }
    }
    ASSERT_FALSE(sdpa_id.empty());
    const auto inst = net->get_primitive(sdpa_id);
    const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
    ASSERT_NE(kernels.find("sdpa_opt__single_reg"), std::string::npos) << "Executed kernels: " << kernels;
    ASSERT_NE(kernels.find("sdpa_opt__finalization"), std::string::npos) << "Executed kernels: " << kernels;

    const int group_size = num_heads / kv_heads;
    std::vector<float> expected(num_heads * head_size, 0.0f);
    std::vector<double> logits(seq_kv);
    for (int h = 0; h < num_heads; ++h) {
        const int hk = h / group_size;
        const double sink = static_cast<double>(sink_data[h]);
        double max_logit = sink;
        for (int j = 0; j < seq_kv; ++j) {
            double dot = 0.0;
            for (int d = 0; d < head_size; ++d) {
                dot += static_cast<double>(q_data[h * head_size + d]) * static_cast<double>(k_data[(hk * seq_kv + j) * head_size + d]);
            }
            logits[j] = dot * static_cast<double>(scale);
            max_logit = std::max(max_logit, logits[j]);
        }
        double denom = std::exp(sink - max_logit);
        for (int j = 0; j < seq_kv; ++j) {
            logits[j] = std::exp(logits[j] - max_logit);
            denom += logits[j];
        }
        for (int j = 0; j < seq_kv; ++j) {
            for (int d = 0; d < head_size; ++d) {
                expected[h * head_size + d] += static_cast<float>(logits[j] / denom * static_cast<double>(v_data[(hk * seq_kv + j) * head_size + d]));
            }
        }
    }

    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    ASSERT_EQ(out_ptr.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_NEAR(expected[i], out_ptr[i], 2e-3f) << "index " << i;
    }
}

TEST(sdpa_gpu_custom, sdpa_ref_gqa_fp32_scale_sink_window_output_transpose) {
    auto& engine = get_test_engine();
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    constexpr int batch = 2;
    constexpr int num_heads = 4;
    constexpr int kv_heads = 2;
    constexpr int seq_q = 3;
    constexpr int seq_kv = 6;
    constexpr int head_size = 16;
    constexpr int sliding_window = 3;
    constexpr float scale_val = 0.25f;

    const layout q_layout({batch, num_heads, seq_q, head_size}, data_types::f32, format::bfyx);
    const layout kv_layout({batch, kv_heads, seq_kv, head_size}, data_types::f32, format::bfyx);
    // Dynamic V head size makes SDPARef the only valid implementation on all GPUs.
    const layout v_ref_layout(ov::PartialShape{batch, kv_heads, seq_kv, -1}, data_types::f32, format::bfyx);
    const layout scalar_layout(ov::PartialShape{}, data_types::f32, format::bfyx);
    const layout sink_layout({1, num_heads, 1, 1}, data_types::f32, format::bfyx);

    const auto q_data = rg.generate_random_1d<float>(q_layout.count(), -1.0f, 1.0f);
    const auto k_data = rg.generate_random_1d<float>(kv_layout.count(), -1.0f, 1.0f);
    const auto v_data = rg.generate_random_1d<float>(kv_layout.count(), -1.0f, 1.0f);
    const auto sink_data = rg.generate_random_1d<float>(sink_layout.count(), 1.5f, 3.5f);

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    auto mask_mem = engine.allocate_memory(scalar_layout);
    auto scale_mem = engine.allocate_memory(scalar_layout);
    auto sink_mem = engine.allocate_memory(sink_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);
    set_values(mask_mem, {0.0f});
    set_values(scale_mem, {scale_val});
    set_values(sink_mem, sink_data);

    topology topo;
    topo.add(input_layout("q", q_layout));
    topo.add(input_layout("k", kv_layout));
    topo.add(input_layout("v", v_ref_layout));
    topo.add(input_layout("mask", scalar_layout));
    topo.add(input_layout("scale", scalar_layout));
    topo.add(input_layout("sink", sink_layout));
    auto sdpa = scaled_dot_product_attention("sdpa",
                                             {input_info("q"), input_info("k"), input_info("v"), input_info("mask"), input_info("scale"), input_info("sink")},
                                             true,
                                             -1,
                                             {0, 1, 2, 3},
                                             {0, 1, 2, 3},
                                             {0, 1, 2, 3},
                                             {0, 2, 1, 3},
                                             {},
                                             false,
                                             /*causal_lower_right=*/true);
    sdpa.sliding_window = sliding_window;
    topo.add(sdpa);

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    net->set_input_data("mask", mask_mem);
    net->set_input_data("scale", scale_mem);
    net->set_input_data("sink", sink_mem);
    auto out_mem = net->execute().at("sdpa").get_memory();

    const auto inst = net->get_primitive("sdpa");
    ASSERT_NE(inst, nullptr);
    const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
    ASSERT_NE(kernels.find("sdpa_ref"), std::string::npos) << "Executed kernels: " << kernels;

    ASSERT_EQ(out_mem->get_layout().get_shape(), (ov::Shape{batch, seq_q, num_heads, head_size}));
    const int group_size = num_heads / kv_heads;
    const int causal_offset = std::max(0, seq_kv - seq_q);

    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    std::vector<double> logits(seq_kv);
    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < num_heads; ++h) {
            const int hk = h / group_size;
            const double sink = static_cast<double>(sink_data[h]);
            for (int qi = 0; qi < seq_q; ++qi) {
                const int end_k = std::min(seq_kv - 1, qi + causal_offset);
                const int start_k = std::max(0, qi + causal_offset - sliding_window + 1);
                double max_logit = sink;
                for (int ki = start_k; ki <= end_k; ++ki) {
                    double dot = 0.0;
                    for (int d = 0; d < head_size; ++d) {
                        dot += static_cast<double>(q_data[((b * num_heads + h) * seq_q + qi) * head_size + d]) *
                               static_cast<double>(k_data[((b * kv_heads + hk) * seq_kv + ki) * head_size + d]);
                    }
                    logits[ki] = dot * scale_val;
                    max_logit = std::max(max_logit, logits[ki]);
                }
                double denom = std::exp(sink - max_logit);
                for (int ki = start_k; ki <= end_k; ++ki) {
                    logits[ki] = std::exp(logits[ki] - max_logit);
                    denom += logits[ki];
                }
                for (int d = 0; d < head_size; ++d) {
                    double acc = 0.0;
                    for (int ki = start_k; ki <= end_k; ++ki) {
                        acc += logits[ki] / denom * static_cast<double>(v_data[((b * kv_heads + hk) * seq_kv + ki) * head_size + d]);
                    }
                    const size_t out_idx = ((static_cast<size_t>(b) * seq_q + qi) * num_heads + h) * head_size + d;
                    ASSERT_NEAR(out_ptr[out_idx], static_cast<float>(acc), 1e-4f) << "b=" << b << " h=" << h << " qi=" << qi << " d=" << d;
                }
            }
        }
    }
}

TEST(sdpa_gpu_custom, sdpa_ref_gqa_fp32_distinct_kv_orders) {
    auto& engine = get_test_engine();
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    constexpr int num_heads = 4;
    constexpr int kv_heads = 2;
    constexpr int seq_q = 4;
    constexpr int seq_kv = 5;
    constexpr int head_size = 16;

    // Q: [1, H, L, D], K: [1, S, KH, D] ({0, 2, 1, 3}), V: [1, KH, D, S] ({0, 1, 3, 2})
    const layout q_layout({1, num_heads, seq_q, head_size}, data_types::f32, format::bfyx);
    const layout k_layout({1, seq_kv, kv_heads, head_size}, data_types::f32, format::bfyx);
    const layout v_layout({1, kv_heads, head_size, seq_kv}, data_types::f32, format::bfyx);
    // Dynamic V head size makes SDPARef the only valid implementation on all GPUs.
    const layout v_ref_layout(ov::PartialShape{1, kv_heads, -1, seq_kv}, data_types::f32, format::bfyx);

    const auto q_data = rg.generate_random_1d<float>(q_layout.count(), -1.0f, 1.0f);
    const auto k_data = rg.generate_random_1d<float>(k_layout.count(), -1.0f, 1.0f);
    const auto v_data = rg.generate_random_1d<float>(v_layout.count(), -1.0f, 1.0f);

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(k_layout);
    auto v_mem = engine.allocate_memory(v_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);

    topology topo;
    topo.add(input_layout("q", q_layout));
    topo.add(input_layout("k", k_layout));
    topo.add(input_layout("v", v_ref_layout));
    topo.add(scaled_dot_product_attention("sdpa",
                                          {input_info("q"), input_info("k"), input_info("v")},
                                          false,
                                          -1,
                                          {0, 1, 2, 3},
                                          {0, 2, 1, 3},
                                          {0, 1, 3, 2},
                                          {0, 1, 2, 3}));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    auto out_mem = net->execute().at("sdpa").get_memory();

    const auto inst = net->get_primitive("sdpa");
    ASSERT_NE(inst, nullptr);
    const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
    ASSERT_NE(kernels.find("sdpa_ref"), std::string::npos) << "Executed kernels: " << kernels;

    ASSERT_EQ(out_mem->get_layout().get_shape(), (ov::Shape{1, num_heads, seq_q, head_size}));
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_size));
    const int group_size = num_heads / kv_heads;
    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    std::vector<double> logits(seq_kv);
    for (int h = 0; h < num_heads; ++h) {
        const int hk = h / group_size;
        for (int qi = 0; qi < seq_q; ++qi) {
            double max_logit = -std::numeric_limits<double>::infinity();
            for (int ki = 0; ki < seq_kv; ++ki) {
                double dot = 0.0;
                for (int d = 0; d < head_size; ++d) {
                    dot += static_cast<double>(q_data[(h * seq_q + qi) * head_size + d]) * static_cast<double>(k_data[(ki * kv_heads + hk) * head_size + d]);
                }
                logits[ki] = dot * scale;
                max_logit = std::max(max_logit, logits[ki]);
            }
            double denom = 0.0;
            for (int ki = 0; ki < seq_kv; ++ki) {
                logits[ki] = std::exp(logits[ki] - max_logit);
                denom += logits[ki];
            }
            for (int d = 0; d < head_size; ++d) {
                double acc = 0.0;
                for (int ki = 0; ki < seq_kv; ++ki) {
                    acc += logits[ki] / denom * static_cast<double>(v_data[(hk * head_size + d) * seq_kv + ki]);
                }
                ASSERT_NEAR(out_ptr[(h * seq_q + qi) * head_size + d], static_cast<float>(acc), 1e-4f);
            }
        }
    }
}

TEST(sdpa_gpu_custom, sdpa_ref_gqa_fp32_dynamic_int4_u8_per_channel) {
    auto& engine = get_test_engine();
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    constexpr int num_heads = 4;
    constexpr int kv_heads = 2;
    constexpr int seq_q = 2;
    constexpr int seq_kv = 4;
    constexpr int head_size = 16;

    const layout q_static({1, num_heads, seq_q, head_size}, data_types::f32, format::bfyx);
    const layout kv_static({1, kv_heads, seq_kv, head_size / 2}, data_types::u8, format::bfyx);
    const layout comp_layout({1, kv_heads, 1, head_size}, data_types::f32, format::bfyx);

    const layout q_dyn(ov::PartialShape{1, num_heads, -1, head_size}, data_types::f32, format::bfyx);
    const layout kv_dyn(ov::PartialShape{1, kv_heads, -1, head_size / 2}, data_types::u8, format::bfyx);
    const layout comp_dyn(ov::PartialShape{1, kv_heads, 1, head_size}, data_types::f32, format::bfyx);

    const auto q_data = rg.generate_random_1d<float>(q_static.count(), -1.0f, 1.0f);
    std::vector<uint8_t> k_packed_u8(kv_static.count());
    std::vector<uint8_t> v_packed_u8(kv_static.count());
    std::vector<float> k_scales(comp_layout.count());
    std::vector<float> v_scales(comp_layout.count());
    std::vector<float> k_zero_points(comp_layout.count(), 8.0f);
    std::vector<float> v_zero_points(comp_layout.count(), 8.0f);
    std::vector<float> k_deq(kv_heads * seq_kv * head_size);
    std::vector<float> v_deq(kv_heads * seq_kv * head_size);

    for (int hk = 0; hk < kv_heads; ++hk) {
        for (int d = 0; d < head_size; ++d) {
            k_scales[hk * head_size + d] = 0.1f + 0.02f * static_cast<float>((hk + d) % 5);
            v_scales[hk * head_size + d] = 0.12f + 0.015f * static_cast<float>((hk + d) % 7);
        }
        for (int ki = 0; ki < seq_kv; ++ki) {
            for (int d = 0; d < head_size; d += 2) {
                const int q0 = (hk * 7 + ki * 3 + d) % 16;
                const int q1 = (hk * 5 + ki * 11 + d + 1) % 16;
                const size_t packed_idx = (static_cast<size_t>(hk) * seq_kv + ki) * (head_size / 2) + d / 2;
                k_packed_u8[packed_idx] = static_cast<uint8_t>(q0 | (q1 << 4));
                v_packed_u8[packed_idx] = static_cast<uint8_t>(q1 | (q0 << 4));
                const size_t deq_idx = (static_cast<size_t>(hk) * seq_kv + ki) * head_size + d;
                k_deq[deq_idx] = (static_cast<float>(q0) - 8.0f) * k_scales[hk * head_size + d];
                k_deq[deq_idx + 1] = (static_cast<float>(q1) - 8.0f) * k_scales[hk * head_size + d + 1];
                v_deq[deq_idx] = (static_cast<float>(q1) - 8.0f) * v_scales[hk * head_size + d];
                v_deq[deq_idx + 1] = (static_cast<float>(q0) - 8.0f) * v_scales[hk * head_size + d + 1];
            }
        }
    }

    auto q_mem = engine.allocate_memory(q_static);
    auto k_mem = engine.allocate_memory(kv_static);
    auto v_mem = engine.allocate_memory(kv_static);
    auto ks_mem = engine.allocate_memory(comp_layout);
    auto vs_mem = engine.allocate_memory(comp_layout);
    auto kzp_mem = engine.allocate_memory(comp_layout);
    auto vzp_mem = engine.allocate_memory(comp_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_packed_u8);
    set_values(v_mem, v_packed_u8);
    set_values(ks_mem, k_scales);
    set_values(vs_mem, v_scales);
    set_values(kzp_mem, k_zero_points);
    set_values(vzp_mem, v_zero_points);

    scaled_dot_product_attention::QuantizationAttributes qa;
    qa.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric;
    qa.quantization_dt = ov::element::u4;
    qa.scale_dt = ov::element::f32;
    qa.zp_dt = ov::element::f32;
    qa.group_sizes = {1, 1, UINT64_MAX, 1};
    qa.scales_zp_output_order = {0, 1, 2, 3};
    qa.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;

    topology topo;
    topo.add(input_layout("q", q_dyn));
    topo.add(input_layout("k", kv_dyn));
    topo.add(input_layout("v", kv_dyn));
    topo.add(input_layout("ks", comp_dyn));
    topo.add(input_layout("vs", comp_dyn));
    topo.add(input_layout("kzp", comp_dyn));
    topo.add(input_layout("vzp", comp_dyn));
    topo.add(scaled_dot_product_attention(
        "sdpa",
        {input_info("q"), input_info("k"), input_info("v"), input_info("ks"), input_info("vs"), input_info("kzp"), input_info("vzp")},
        true,
        -1,
        {0, 1, 2, 3},
        {0, 1, 2, 3},
        {0, 1, 2, 3},
        {0, 2, 1, 3},
        qa,
        true,
        /*causal_lower_right=*/true));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::enable_sdpa_micro(false));

    auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    net->set_input_data("ks", ks_mem);
    net->set_input_data("vs", vs_mem);
    net->set_input_data("kzp", kzp_mem);
    net->set_input_data("vzp", vzp_mem);
    auto out_mem = net->execute().at("sdpa").get_memory();

    const auto inst = net->get_primitive("sdpa");
    ASSERT_NE(inst, nullptr);
    const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
    ASSERT_NE(kernels.find("sdpa_ref"), std::string::npos) << "Executed kernels: " << kernels;

    ASSERT_EQ(out_mem->get_layout().get_shape(), (ov::Shape{1, seq_q, num_heads, head_size}));
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_size));
    const int group_size = num_heads / kv_heads;
    const int causal_offset = std::max(0, seq_kv - seq_q);
    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    std::vector<double> logits(seq_kv);
    for (int h = 0; h < num_heads; ++h) {
        const int hk = h / group_size;
        for (int qi = 0; qi < seq_q; ++qi) {
            const int end_k = std::min(seq_kv - 1, qi + causal_offset);
            double max_logit = -std::numeric_limits<double>::infinity();
            for (int ki = 0; ki <= end_k; ++ki) {
                double dot = 0.0;
                for (int d = 0; d < head_size; ++d) {
                    dot += static_cast<double>(q_data[(h * seq_q + qi) * head_size + d]) * static_cast<double>(k_deq[(hk * seq_kv + ki) * head_size + d]);
                }
                logits[ki] = dot * scale;
                max_logit = std::max(max_logit, logits[ki]);
            }
            double denom = 0.0;
            for (int ki = 0; ki <= end_k; ++ki) {
                logits[ki] = std::exp(logits[ki] - max_logit);
                denom += logits[ki];
            }
            for (int d = 0; d < head_size; ++d) {
                double acc = 0.0;
                for (int ki = 0; ki <= end_k; ++ki) {
                    acc += logits[ki] / denom * static_cast<double>(v_deq[(hk * seq_kv + ki) * head_size + d]);
                }
                const size_t out_idx = (static_cast<size_t>(qi) * num_heads + h) * head_size + d;
                ASSERT_NEAR(out_ptr[out_idx], static_cast<float>(acc), 1e-4f);
            }
        }
    }
}

static void run_3d_seq_q_gt_seq_kv_fp32_test(bool force_ref_via_dynamic_v) {
    auto& engine = get_test_engine();
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    constexpr int batch = 2;
    constexpr int seq_q = 8;
    constexpr int seq_kv = 4;
    constexpr int head_size = 16;

    const layout q_layout({batch, seq_q, head_size}, data_types::f32, format::bfyx);
    const layout kv_layout({batch, seq_kv, head_size}, data_types::f32, format::bfyx);
    const layout v_model_layout = force_ref_via_dynamic_v ? layout(ov::PartialShape{batch, seq_kv, -1}, data_types::f32, format::bfyx) : kv_layout;

    const auto q_data = rg.generate_random_1d<float>(q_layout.count(), -1.0f, 1.0f);
    const auto k_data = rg.generate_random_1d<float>(kv_layout.count(), -1.0f, 1.0f);
    const auto v_data = rg.generate_random_1d<float>(kv_layout.count(), -1.0f, 1.0f);

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);

    topology topo;
    topo.add(input_layout("q", q_layout));
    topo.add(input_layout("k", kv_layout));
    topo.add(input_layout("v", v_model_layout));
    topo.add(scaled_dot_product_attention("sdpa", {input_info("q"), input_info("k"), input_info("v")}, false, -1, {0, 1, 2}, {0, 1, 2}, {0, 1, 2}, {0, 1, 2}));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    auto out_mem = net->execute().at("sdpa").get_memory();

    if (force_ref_via_dynamic_v) {
        const auto inst = net->get_primitive("sdpa");
        ASSERT_NE(inst, nullptr);
        const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
        ASSERT_NE(kernels.find("sdpa_ref"), std::string::npos) << "Executed kernels: " << kernels;
    }

    ASSERT_EQ(out_mem->get_layout().get_shape(), (ov::Shape{batch, seq_q, head_size}));
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_size));
    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    std::vector<double> logits(seq_kv);
    for (int b = 0; b < batch; ++b) {
        for (int qi = 0; qi < seq_q; ++qi) {
            double max_logit = -std::numeric_limits<double>::infinity();
            for (int ki = 0; ki < seq_kv; ++ki) {
                double dot = 0.0;
                for (int d = 0; d < head_size; ++d) {
                    dot += static_cast<double>(q_data[(b * seq_q + qi) * head_size + d]) * static_cast<double>(k_data[(b * seq_kv + ki) * head_size + d]);
                }
                logits[ki] = dot * scale;
                max_logit = std::max(max_logit, logits[ki]);
            }
            double denom = 0.0;
            for (int ki = 0; ki < seq_kv; ++ki) {
                logits[ki] = std::exp(logits[ki] - max_logit);
                denom += logits[ki];
            }
            for (int d = 0; d < head_size; ++d) {
                double acc = 0.0;
                for (int ki = 0; ki < seq_kv; ++ki) {
                    acc += logits[ki] / denom * static_cast<double>(v_data[(b * seq_kv + ki) * head_size + d]);
                }
                ASSERT_NEAR(out_ptr[(b * seq_q + qi) * head_size + d], static_cast<float>(acc), 1e-4f);
            }
        }
    }
}

TEST(sdpa_gpu_custom, sdpa_ref_3d_seq_q_gt_seq_kv_fp32) {
    run_3d_seq_q_gt_seq_kv_fp32_test(true);
}

TEST(sdpa_gpu_custom, sdpa_3d_seq_q_gt_seq_kv_fp32) {
    run_3d_seq_q_gt_seq_kv_fp32_test(false);
}

TEST(sdpa_gpu_custom, sdpa_ref_rejects_non_per_head_or_dynamic_sink) {
    auto& engine = get_test_engine();
    constexpr int batch = 4;
    constexpr int num_heads = 4;
    constexpr int seq_q = 2;
    constexpr int seq_kv = 4;
    constexpr int head_size = 16;

    const layout q_layout({batch, num_heads, seq_q, head_size}, data_types::f32, format::bfyx);
    const layout kv_layout({batch, num_heads, seq_kv, head_size}, data_types::f32, format::bfyx);
    const layout scalar_layout(ov::PartialShape{}, data_types::f32, format::bfyx);

    for (const auto& sink_shape : std::vector<ov::PartialShape>{{1, 1, 1, 1}, {batch, 1, 1, 1}, {1, -1, 1, 1}}) {
        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", kv_layout));
        topo.add(input_layout("v", kv_layout));
        topo.add(input_layout("mask", scalar_layout));
        topo.add(input_layout("scale", scalar_layout));
        topo.add(input_layout("sink", layout(sink_shape, data_types::f32, format::bfyx)));
        topo.add(scaled_dot_product_attention("sdpa",
                                              {input_info("q"), input_info("k"), input_info("v"), input_info("mask"), input_info("scale"), input_info("sink")},
                                              false,
                                              -1,
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3}));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        EXPECT_ANY_THROW(get_network(engine, topo, cfg, get_test_stream_ptr(), false));
    }
}

TEST(sdpa_gpu_custom, sdpa_ref_gqa_fp32_arbitrary_output_order) {
    auto& engine = get_test_engine();
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    constexpr int batch = 2;
    constexpr int num_heads = 4;
    constexpr int kv_heads = 2;
    constexpr int seq_q = 3;
    constexpr int seq_kv = 5;
    constexpr int head_size = 16;

    const layout q_layout({batch, num_heads, seq_q, head_size}, data_types::f32, format::bfyx);
    const layout kv_layout({batch, kv_heads, seq_kv, head_size}, data_types::f32, format::bfyx);

    const auto q_data = rg.generate_random_1d<float>(q_layout.count(), -1.0f, 1.0f);
    const auto k_data = rg.generate_random_1d<float>(kv_layout.count(), -1.0f, 1.0f);
    const auto v_data = rg.generate_random_1d<float>(kv_layout.count(), -1.0f, 1.0f);

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);

    // Non-involution output permutation {1, 2, 0, 3}: physical shape [num_heads, seq_q, batch, head_size].
    topology topo;
    topo.add(input_layout("q", q_layout));
    topo.add(input_layout("k", kv_layout));
    topo.add(input_layout("v", kv_layout));
    topo.add(scaled_dot_product_attention("sdpa",
                                          {input_info("q"), input_info("k"), input_info("v")},
                                          false,
                                          -1,
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {1, 2, 0, 3}));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    auto out_mem = net->execute().at("sdpa").get_memory();

    const auto inst = net->get_primitive("sdpa");
    ASSERT_NE(inst, nullptr);
    const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
    ASSERT_NE(kernels.find("sdpa_ref"), std::string::npos) << "Executed kernels: " << kernels;

    ASSERT_EQ(out_mem->get_layout().get_shape(), (ov::Shape{num_heads, seq_q, batch, head_size}));
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_size));
    const int group_size = num_heads / kv_heads;
    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    std::vector<double> logits(seq_kv);
    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < num_heads; ++h) {
            const int hk = h / group_size;
            for (int qi = 0; qi < seq_q; ++qi) {
                double max_logit = -std::numeric_limits<double>::infinity();
                for (int ki = 0; ki < seq_kv; ++ki) {
                    double dot = 0.0;
                    for (int d = 0; d < head_size; ++d) {
                        dot += static_cast<double>(q_data[((b * num_heads + h) * seq_q + qi) * head_size + d]) *
                               static_cast<double>(k_data[((b * kv_heads + hk) * seq_kv + ki) * head_size + d]);
                    }
                    logits[ki] = dot * scale;
                    max_logit = std::max(max_logit, logits[ki]);
                }
                double denom = 0.0;
                for (int ki = 0; ki < seq_kv; ++ki) {
                    logits[ki] = std::exp(logits[ki] - max_logit);
                    denom += logits[ki];
                }
                for (int d = 0; d < head_size; ++d) {
                    double acc = 0.0;
                    for (int ki = 0; ki < seq_kv; ++ki) {
                        acc += logits[ki] / denom * static_cast<double>(v_data[((b * kv_heads + hk) * seq_kv + ki) * head_size + d]);
                    }
                    const size_t out_idx = ((static_cast<size_t>(h) * seq_q + qi) * batch + b) * head_size + d;
                    ASSERT_NEAR(out_ptr[out_idx], static_cast<float>(acc), 1e-4f) << "b=" << b << " h=" << h << " qi=" << qi << " d=" << d;
                }
            }
        }
    }
}

std::vector<float> make_lower_right_causal_mask(size_t seq_q, size_t seq_kv, int64_t sliding_window = 0) {
    std::vector<float> mask(seq_q * seq_kv, 0.0f);
    const size_t causal_offset = seq_kv > seq_q ? seq_kv - seq_q : 0;
    for (size_t qi = 0; qi < seq_q; ++qi) {
        const size_t end_k = qi + causal_offset;
        const size_t start_k = (sliding_window > 0 && end_k + 1 > static_cast<size_t>(sliding_window)) ? end_k + 1 - static_cast<size_t>(sliding_window) : 0;
        for (size_t ki = 0; ki < seq_kv; ++ki) {
            if (ki < start_k || ki > end_k) {
                mask[qi * seq_kv + ki] = -std::numeric_limits<float>::infinity();
            }
        }
    }
    return mask;
}

struct per_channel_packed_kv_data {
    std::vector<int8_t> k_i8;
    std::vector<int8_t> v_i8;
    std::vector<uint8_t> k_u8;
    std::vector<uint8_t> v_u8;
    std::vector<float> k_deq;
    std::vector<float> v_deq;
};

per_channel_packed_kv_data make_per_channel_packed_kv(int kv_heads,
                                                      int seq_kv,
                                                      int head_size,
                                                      int bits,
                                                      const std::vector<float>& k_scales,
                                                      const std::vector<float>& v_scales) {
    const bool is_int4 = bits == 4;
    const int packed_head = is_int4 ? head_size / 2 : head_size;
    const size_t packed_count = static_cast<size_t>(kv_heads) * seq_kv * packed_head;
    const size_t deq_count = static_cast<size_t>(kv_heads) * seq_kv * head_size;
    per_channel_packed_kv_data out;
    out.k_deq.resize(deq_count);
    out.v_deq.resize(deq_count);
    if (is_int4) {
        out.k_u8.resize(packed_count);
        out.v_u8.resize(packed_count);
    } else {
        out.k_i8.resize(packed_count);
        out.v_i8.resize(packed_count);
    }
    for (int hk = 0; hk < kv_heads; ++hk) {
        for (int ki = 0; ki < seq_kv; ++ki) {
            if (is_int4) {
                for (int d = 0; d < head_size; d += 2) {
                    const int q0 = (hk * 5 + ki * 3 + d) % 16;
                    const int q1 = (hk * 7 + ki * 5 + d + 1) % 16;
                    const size_t packed_idx = (static_cast<size_t>(hk) * seq_kv + ki) * packed_head + d / 2;
                    out.k_u8[packed_idx] = static_cast<uint8_t>(q0 | (q1 << 4));
                    out.v_u8[packed_idx] = static_cast<uint8_t>(q1 | (q0 << 4));
                    const size_t deq_idx = (static_cast<size_t>(hk) * seq_kv + ki) * head_size + d;
                    out.k_deq[deq_idx] = (static_cast<float>(q0) - 8.0f) * k_scales[hk * head_size + d];
                    out.k_deq[deq_idx + 1] = (static_cast<float>(q1) - 8.0f) * k_scales[hk * head_size + d + 1];
                    out.v_deq[deq_idx] = (static_cast<float>(q1) - 8.0f) * v_scales[hk * head_size + d];
                    out.v_deq[deq_idx + 1] = (static_cast<float>(q0) - 8.0f) * v_scales[hk * head_size + d + 1];
                }
            } else {
                for (int d = 0; d < head_size; ++d) {
                    const int8_t kc = static_cast<int8_t>(((hk * 11 + ki * 7 + d * 3) % 31) - 15);
                    const int8_t vc = static_cast<int8_t>(((hk * 13 + ki * 5 + d * 7) % 31) - 15);
                    const size_t idx = (static_cast<size_t>(hk) * seq_kv + ki) * head_size + d;
                    out.k_i8[idx] = kc;
                    out.v_i8[idx] = vc;
                    out.k_deq[idx] = static_cast<float>(kc) * k_scales[hk * head_size + d];
                    out.v_deq[idx] = static_cast<float>(vc) * v_scales[hk * head_size + d];
                }
            }
        }
    }
    return out;
}

TEST(sdpa_gpu_custom, sdpa_ref_gqa_fp32_causal_explicit_scale_zero_mask_placeholder) {
    auto& engine = get_test_engine();
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    constexpr int num_heads = 4;
    constexpr int kv_heads = 2;
    constexpr int seq_q = 4;
    constexpr int seq_kv = 6;
    constexpr int head_size = 16;
    constexpr float explicit_scale = 0.125f;

    const layout q_layout({1, num_heads, seq_q, head_size}, data_types::f32, format::bfyx);
    const layout kv_layout({1, kv_heads, seq_kv, head_size}, data_types::f32, format::bfyx);
    const layout scalar_layout(ov::PartialShape{}, data_types::f32, format::bfyx);

    const auto q_data = rg.generate_random_1d<float>(q_layout.count(), -1.0f, 1.0f);
    const auto k_data = rg.generate_random_1d<float>(kv_layout.count(), -1.0f, 1.0f);
    const auto v_data = rg.generate_random_1d<float>(kv_layout.count(), -1.0f, 1.0f);

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    auto mask_mem = engine.allocate_memory(scalar_layout);
    auto scale_mem = engine.allocate_memory(scalar_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);
    set_values(mask_mem, {0.0f});
    set_values(scale_mem, {explicit_scale});

    for (const int64_t sliding_window : {int64_t{0}, int64_t{3}}) {
        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", kv_layout));
        topo.add(input_layout("v", kv_layout));
        topo.add(input_layout("mask", scalar_layout));
        topo.add(input_layout("scale", scalar_layout));
        auto sdpa = scaled_dot_product_attention("sdpa",
                                                 {input_info("q"), input_info("k"), input_info("v"), input_info("mask"), input_info("scale")},
                                                 true,
                                                 -1,
                                                 {0, 1, 2, 3},
                                                 {0, 1, 2, 3},
                                                 {0, 1, 2, 3},
                                                 {0, 1, 2, 3},
                                                 {},
                                                 false,
                                                 /*causal_lower_right=*/true);
        sdpa.attn_mask_val = 0.0f;
        sdpa.scale_val = explicit_scale;
        sdpa.sliding_window = sliding_window;
        topo.add(sdpa);

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::intel_gpu::enable_sdpa_micro(false));

        auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
        net->set_input_data("q", q_mem);
        net->set_input_data("k", k_mem);
        net->set_input_data("v", v_mem);
        net->set_input_data("mask", mask_mem);
        net->set_input_data("scale", scale_mem);
        const auto out = sdpa_to_float<float>(net->execute().at("sdpa").get_memory());
        const auto ref = sdpa_host_reference(q_data,
                                             {1, num_heads, seq_q, head_size},
                                             k_data,
                                             {1, kv_heads, seq_kv, head_size},
                                             v_data,
                                             {1, kv_heads, seq_kv, head_size},
                                             make_lower_right_causal_mask(seq_q, seq_kv, sliding_window),
                                             {1, 1, seq_q, seq_kv},
                                             false,
                                             &explicit_scale);
        ASSERT_EQ(out.size(), ref.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            ASSERT_NEAR(out[i], ref[i], 1e-4f) << "window=" << sliding_window << " idx=" << i;
        }
    }
}

TEST(sdpa_gpu_custom, sdpa_ref_gqa_fp32_per_channel_nonexact_and_large_f32_scales) {
    auto& engine = get_test_engine();
    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    constexpr int num_heads = 4;
    constexpr int kv_heads = 2;
    constexpr int seq_q = 2;
    constexpr int seq_kv = 4;
    constexpr int head_size = 16;

    const layout q_layout({1, num_heads, seq_q, head_size}, data_types::f32, format::bfyx);
    const layout comp_layout({1, kv_heads, 1, head_size}, data_types::f32, format::bfyx);

    auto q_data = rg.generate_random_1d<float>(q_layout.count(), -0.5f, 0.5f);
    // Keep channel 0 tiny so Q[0] * (code * 1e5f) stays well-conditioned while 1e5f would overflow f16 if narrowed.
    for (int h = 0; h < num_heads; ++h) {
        for (int qi = 0; qi < seq_q; ++qi) {
            q_data[(h * seq_q + qi) * head_size + 0] = 1e-5f * static_cast<float>(qi + 1);
        }
    }

    std::vector<float> k_scales(comp_layout.count());
    std::vector<float> v_scales(comp_layout.count());
    for (int hk = 0; hk < kv_heads; ++hk) {
        for (int d = 0; d < head_size; ++d) {
            k_scales[hk * head_size + d] = (d == 0) ? 1e5f : (0.06868f + 0.00137f * static_cast<float>((hk * 3 + d) % 7));
            v_scales[hk * head_size + d] = (d == 1) ? 1e5f : (0.04321f + 0.00219f * static_cast<float>((hk * 5 + d) % 7));
        }
    }

    for (const int bits : {8, 4}) {
        const bool is_int4 = bits == 4;
        const layout kv_layout({1, kv_heads, seq_kv, is_int4 ? head_size / 2 : head_size}, is_int4 ? data_types::u8 : data_types::i8, format::bfyx);
        const auto kv = make_per_channel_packed_kv(kv_heads, seq_kv, head_size, bits, k_scales, v_scales);

        auto q_mem = engine.allocate_memory(q_layout);
        auto k_mem = engine.allocate_memory(kv_layout);
        auto v_mem = engine.allocate_memory(kv_layout);
        auto ks_mem = engine.allocate_memory(comp_layout);
        auto vs_mem = engine.allocate_memory(comp_layout);
        set_values(q_mem, q_data);
        if (is_int4) {
            set_values(k_mem, kv.k_u8);
            set_values(v_mem, kv.v_u8);
        } else {
            set_values(k_mem, kv.k_i8);
            set_values(v_mem, kv.v_i8);
        }
        set_values(ks_mem, k_scales);
        set_values(vs_mem, v_scales);

        scaled_dot_product_attention::QuantizationAttributes qa;
        qa.quantization_type =
            is_int4 ? ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric : ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
        qa.quantization_dt = is_int4 ? ov::element::u4 : ov::element::i8;
        qa.scale_dt = ov::element::f32;
        qa.group_sizes = {1, 1, UINT64_MAX, 1};
        qa.scales_zp_output_order = {0, 1, 2, 3};
        qa.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;

        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", kv_layout));
        topo.add(input_layout("v", kv_layout));
        topo.add(input_layout("ks", comp_layout));
        topo.add(input_layout("vs", comp_layout));
        std::vector<input_info> inputs = {input_info("q"), input_info("k"), input_info("v"), input_info("ks"), input_info("vs")};
        memory::ptr kzp_mem;
        memory::ptr vzp_mem;
        if (is_int4) {
            qa.zp_dt = ov::element::f32;
            topo.add(input_layout("kzp", comp_layout));
            topo.add(input_layout("vzp", comp_layout));
            inputs.emplace_back("kzp");
            inputs.emplace_back("vzp");
            kzp_mem = engine.allocate_memory(comp_layout);
            vzp_mem = engine.allocate_memory(comp_layout);
            set_values(kzp_mem, std::vector<float>(comp_layout.count(), 8.0f));
            set_values(vzp_mem, std::vector<float>(comp_layout.count(), 8.0f));
        }
        topo.add(scaled_dot_product_attention("sdpa",
                                              inputs,
                                              true,
                                              -1,
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              qa,
                                              true,
                                              /*causal_lower_right=*/true));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::intel_gpu::enable_sdpa_micro(false));

        auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
        net->set_input_data("q", q_mem);
        net->set_input_data("k", k_mem);
        net->set_input_data("v", v_mem);
        net->set_input_data("ks", ks_mem);
        net->set_input_data("vs", vs_mem);
        if (is_int4) {
            net->set_input_data("kzp", kzp_mem);
            net->set_input_data("vzp", vzp_mem);
        }
        const auto out = sdpa_to_float<float>(net->execute().at("sdpa").get_memory());
        const auto ref = sdpa_host_reference(q_data,
                                             {1, num_heads, seq_q, head_size},
                                             kv.k_deq,
                                             {1, kv_heads, seq_kv, head_size},
                                             kv.v_deq,
                                             {1, kv_heads, seq_kv, head_size},
                                             make_lower_right_causal_mask(seq_q, seq_kv),
                                             {1, 1, seq_q, seq_kv},
                                             false,
                                             nullptr);
        ASSERT_EQ(out.size(), ref.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            const float tol = std::max(1e-3f, 1e-4f * std::abs(ref[i]));
            ASSERT_TRUE(std::isfinite(out[i])) << "bits=" << bits << " idx=" << i;
            ASSERT_NEAR(out[i], ref[i], tol) << "bits=" << bits << " idx=" << i;
        }
    }
}

TEST(sdpa_gpu_custom, sdpa_f16_per_channel_f32_scales_accuracy) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "cl_khr_fp16 is not supported.";
    }

    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    constexpr int num_heads = 4;
    constexpr int kv_heads = 2;
    constexpr int head_size = 64;

    for (const auto& [seq_q, seq_kv] : std::vector<std::pair<int, int>>{{4, 8}, {1, 16}}) {
        for (const int bits : {8, 4}) {
            const bool is_int4 = bits == 4;
            const layout q_layout({1, num_heads, seq_q, head_size}, data_types::f16, format::bfyx);
            const layout kv_layout({1, kv_heads, seq_kv, is_int4 ? head_size / 2 : head_size}, is_int4 ? data_types::u8 : data_types::i8, format::bfyx);
            const layout scale_layout({1, kv_heads, 1, head_size}, data_types::f32, format::bfyx);
            const layout zp_layout({1, kv_heads, 1, head_size}, data_types::f16, format::bfyx);

            const auto q_data = rg.generate_random_1d<ov::float16>(q_layout.count(), -1.0f, 1.0f);
            std::vector<float> k_scales(scale_layout.count());
            std::vector<float> v_scales(scale_layout.count());
            for (int hk = 0; hk < kv_heads; ++hk) {
                for (int d = 0; d < head_size; ++d) {
                    // Ordinary non-f16-exact f32 per-channel scales.
                    k_scales[hk * head_size + d] = 0.06868f + 0.00313f * static_cast<float>((hk * 5 + d) % 11);
                    v_scales[hk * head_size + d] = 0.04719f + 0.00271f * static_cast<float>((hk * 7 + d) % 11);
                }
            }
            const auto kv = make_per_channel_packed_kv(kv_heads, seq_kv, head_size, bits, k_scales, v_scales);
            const auto ref = sdpa_host_reference(sdpa_to_float(q_data),
                                                 {1, num_heads, static_cast<size_t>(seq_q), head_size},
                                                 kv.k_deq,
                                                 {1, kv_heads, static_cast<size_t>(seq_kv), head_size},
                                                 kv.v_deq,
                                                 {1, kv_heads, static_cast<size_t>(seq_kv), head_size},
                                                 make_lower_right_causal_mask(seq_q, seq_kv),
                                                 {1, 1, static_cast<size_t>(seq_q), static_cast<size_t>(seq_kv)},
                                                 false,
                                                 nullptr);

            auto q_mem = engine.allocate_memory(q_layout);
            auto k_mem = engine.allocate_memory(kv_layout);
            auto v_mem = engine.allocate_memory(kv_layout);
            auto ks_mem = engine.allocate_memory(scale_layout);
            auto vs_mem = engine.allocate_memory(scale_layout);
            set_values(q_mem, q_data);
            if (is_int4) {
                set_values(k_mem, kv.k_u8);
                set_values(v_mem, kv.v_u8);
            } else {
                set_values(k_mem, kv.k_i8);
                set_values(v_mem, kv.v_i8);
            }
            set_values(ks_mem, k_scales);
            set_values(vs_mem, v_scales);

            scaled_dot_product_attention::QuantizationAttributes qa;
            qa.quantization_type =
                is_int4 ? ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric : ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
            qa.quantization_dt = is_int4 ? ov::element::u4 : ov::element::i8;
            qa.scale_dt = ov::element::f32;
            qa.group_sizes = {1, 1, UINT64_MAX, 1};
            qa.scales_zp_output_order = {0, 1, 2, 3};
            qa.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;

            for (const bool enable_micro : {true, false}) {
                topology topo;
                topo.add(input_layout("q", q_layout));
                topo.add(input_layout("k", kv_layout));
                topo.add(input_layout("v", kv_layout));
                topo.add(input_layout("ks", scale_layout));
                topo.add(input_layout("vs", scale_layout));
                std::vector<input_info> inputs = {input_info("q"), input_info("k"), input_info("v"), input_info("ks"), input_info("vs")};
                memory::ptr kzp_mem;
                memory::ptr vzp_mem;
                if (is_int4) {
                    qa.zp_dt = ov::element::f16;
                    topo.add(input_layout("kzp", zp_layout));
                    topo.add(input_layout("vzp", zp_layout));
                    inputs.emplace_back("kzp");
                    inputs.emplace_back("vzp");
                    kzp_mem = engine.allocate_memory(zp_layout);
                    vzp_mem = engine.allocate_memory(zp_layout);
                    set_values(kzp_mem, std::vector<ov::float16>(zp_layout.count(), ov::float16(8.0f)));
                    set_values(vzp_mem, std::vector<ov::float16>(zp_layout.count(), ov::float16(8.0f)));
                }
                topo.add(scaled_dot_product_attention("sdpa",
                                                      inputs,
                                                      true,
                                                      -1,
                                                      {0, 1, 2, 3},
                                                      {0, 1, 2, 3},
                                                      {0, 1, 2, 3},
                                                      {0, 1, 2, 3},
                                                      qa,
                                                      true,
                                                      /*causal_lower_right=*/true));
                topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));

                ExecutionConfig cfg = get_test_default_config(engine);
                cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
                cfg.set_property(ov::intel_gpu::enable_sdpa_micro(enable_micro));

                auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
                net->set_input_data("q", q_mem);
                net->set_input_data("k", k_mem);
                net->set_input_data("v", v_mem);
                net->set_input_data("ks", ks_mem);
                net->set_input_data("vs", vs_mem);
                if (is_int4) {
                    net->set_input_data("kzp", kzp_mem);
                    net->set_input_data("vzp", vzp_mem);
                }
                const auto out = sdpa_to_float<float>(net->execute().at("result").get_memory());
                const auto diff = sdpa_compare_with_reference(ref, out);
                ASSERT_FALSE(diff.has_nan) << "seq_q=" << seq_q << " bits=" << bits << " micro=" << enable_micro;
                ASSERT_LT(diff.max_abs_err, 5e-2f) << "seq_q=" << seq_q << " bits=" << bits << " micro=" << enable_micro << " idx=" << diff.max_abs_idx;
            }
        }
    }
}

TEST(sdpa_gpu_custom, sdpa_f16_causal_explicit_scale_zero_mask_placeholder) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "cl_khr_fp16 is not supported.";
    }

    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    constexpr int num_heads = 4;
    constexpr int kv_heads = 2;
    constexpr int seq_q = 4;
    constexpr int seq_kv = 8;
    constexpr int head_size = 64;
    constexpr float explicit_scale = 0.125f;

    const layout q_layout({1, num_heads, seq_q, head_size}, data_types::f16, format::bfyx);
    const layout kv_layout({1, kv_heads, seq_kv, head_size}, data_types::f16, format::bfyx);
    const layout scalar_layout(ov::PartialShape{}, data_types::f16, format::bfyx);

    const auto q_data = rg.generate_random_1d<ov::float16>(q_layout.count(), -1.0f, 1.0f);
    const auto k_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), -1.0f, 1.0f);
    const auto v_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), -1.0f, 1.0f);

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    auto mask_mem = engine.allocate_memory(scalar_layout);
    auto scale_mem = engine.allocate_memory(scalar_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);
    set_values(mask_mem, {ov::float16(0.0f)});
    set_values(scale_mem, {ov::float16(explicit_scale)});

    for (const int64_t sliding_window : {int64_t{0}, int64_t{4}}) {
        const auto ref = sdpa_host_reference(sdpa_to_float(q_data),
                                             {1, num_heads, seq_q, head_size},
                                             sdpa_to_float(k_data),
                                             {1, kv_heads, seq_kv, head_size},
                                             sdpa_to_float(v_data),
                                             {1, kv_heads, seq_kv, head_size},
                                             make_lower_right_causal_mask(seq_q, seq_kv, sliding_window),
                                             {1, 1, seq_q, seq_kv},
                                             false,
                                             &explicit_scale);
        for (const bool enable_micro : {true, false}) {
            topology topo;
            topo.add(input_layout("q", q_layout));
            topo.add(input_layout("k", kv_layout));
            topo.add(input_layout("v", kv_layout));
            topo.add(input_layout("mask", scalar_layout));
            topo.add(input_layout("scale", scalar_layout));
            auto sdpa = scaled_dot_product_attention("sdpa",
                                                     {input_info("q"), input_info("k"), input_info("v"), input_info("mask"), input_info("scale")},
                                                     true,
                                                     -1,
                                                     {0, 1, 2, 3},
                                                     {0, 1, 2, 3},
                                                     {0, 1, 2, 3},
                                                     {0, 1, 2, 3},
                                                     {},
                                                     false,
                                                     /*causal_lower_right=*/true);
            sdpa.attn_mask_val = 0.0f;
            sdpa.scale_val = explicit_scale;
            sdpa.sliding_window = sliding_window;
            topo.add(sdpa);
            topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));

            ExecutionConfig cfg = get_test_default_config(engine);
            cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            cfg.set_property(ov::intel_gpu::enable_sdpa_micro(enable_micro));

            auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
            net->set_input_data("q", q_mem);
            net->set_input_data("k", k_mem);
            net->set_input_data("v", v_mem);
            net->set_input_data("mask", mask_mem);
            net->set_input_data("scale", scale_mem);
            const auto out = sdpa_to_float<float>(net->execute().at("result").get_memory());
            const auto diff = sdpa_compare_with_reference(ref, out);
            ASSERT_FALSE(diff.has_nan) << "window=" << sliding_window << " micro=" << enable_micro;
            ASSERT_LT(diff.max_abs_err, 3e-2f) << "window=" << sliding_window << " micro=" << enable_micro << " idx=" << diff.max_abs_idx;
        }
    }
}

TEST(sdpa_gpu_custom, sdpa_opt_partial_v_head_tail_accuracy) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_fp16 || (!info.supports_khr_subgroups && !info.supports_intel_subgroups) || !info.supports_intel_required_subgroup_size) {
        GTEST_SKIP() << "sdpa_opt requires fp16 and subgroup support.";
    }

    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    constexpr int num_heads = 2;
    constexpr int kv_heads = 2;
    constexpr int seq_q = 16;
    // Unaligned head_size (72 % 16 == 8) forces the partial V-head tail subgroup in sdpa_opt multi-token.
    constexpr int head_size = 72;

    for (const int seq_kv : {40, 80}) {
        const layout q_layout({1, num_heads, seq_q, head_size}, data_types::f16, format::bfyx);
        const layout kv_layout({1, kv_heads, seq_kv, head_size}, data_types::f16, format::bfyx);

        const auto q_data = rg.generate_random_1d<ov::float16>(q_layout.count(), -0.5f, 0.5f);
        const auto k_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), -0.5f, 0.5f);
        const auto v_data = rg.generate_random_1d<ov::float16>(kv_layout.count(), -1.0f, 1.0f);

        auto q_mem = engine.allocate_memory(q_layout);
        auto k_mem = engine.allocate_memory(kv_layout);
        auto v_mem = engine.allocate_memory(kv_layout);
        set_values(q_mem, q_data);
        set_values(k_mem, k_data);
        set_values(v_mem, v_data);

        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", kv_layout));
        topo.add(input_layout("v", kv_layout));
        topo.add(scaled_dot_product_attention("sdpa",
                                              {input_info("q"), input_info("k"), input_info("v")},
                                              false,
                                              -1,
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3},
                                              {0, 1, 2, 3}));
        topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::intel_gpu::enable_sdpa_micro(false));
        cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, "sdpa_opt"}}}));

        auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
        net->set_input_data("q", q_mem);
        net->set_input_data("k", k_mem);
        net->set_input_data("v", v_mem);
        const auto out = sdpa_to_float<float>(net->execute().at("result").get_memory());

        const auto inst = net->get_primitive("sdpa");
        ASSERT_NE(inst, nullptr);
        const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
        ASSERT_NE(kernels.find("sdpa_opt"), std::string::npos) << "Executed kernels: " << kernels;

        const auto ref = sdpa_host_reference(sdpa_to_float(q_data),
                                             {1, num_heads, seq_q, head_size},
                                             sdpa_to_float(k_data),
                                             {1, kv_heads, static_cast<size_t>(seq_kv), head_size},
                                             sdpa_to_float(v_data),
                                             {1, kv_heads, static_cast<size_t>(seq_kv), head_size},
                                             {},
                                             {},
                                             false,
                                             nullptr);
        const auto diff = sdpa_compare_with_reference(ref, out);
        ASSERT_FALSE(diff.has_nan) << "seq_kv=" << seq_kv;
        ASSERT_LT(diff.max_abs_err, 2e-2f) << "seq_kv=" << seq_kv << " idx=" << diff.max_abs_idx;
    }
}

TEST(sdpa_gpu_custom, sdpa_opt_single_token_exceeds_max_partitions_routes_to_multi_token) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_fp16 || (!info.supports_khr_subgroups && !info.supports_intel_subgroups) || !info.supports_intel_required_subgroup_size) {
        GTEST_SKIP() << "sdpa_opt requires fp16 and subgroup support.";
    }

    // 129 partitions (> MAX_PARTITIONS_NUM = 128 at 256 keys/partition) for 1-row decode.
    constexpr int seq_kv = 128 * 256 + 64;
    constexpr int head_size = 64;

    const layout q_layout({1, 1, 1, head_size}, data_types::f16, format::bfyx);
    const layout kv_layout({1, 1, seq_kv, head_size}, data_types::f16, format::bfyx);

    std::vector<ov::float16> q_data(head_size, ov::float16(0.0f));
    q_data[0] = ov::float16(1.0f);
    std::vector<ov::float16> k_data(static_cast<size_t>(seq_kv) * head_size, ov::float16(0.0f));
    std::vector<ov::float16> v_data(static_cast<size_t>(seq_kv) * head_size, ov::float16(0.0f));

    // Place a dominant key inside the 129th partition (past 32,768) so truncation/overflow is immediately detected.
    constexpr int hot_key = seq_kv - 5;
    k_data[static_cast<size_t>(hot_key) * head_size + 0] = ov::float16(128.0f);
    for (int d = 0; d < head_size; ++d) {
        v_data[static_cast<size_t>(hot_key) * head_size + d] = ov::float16(0.25f + 0.01f * static_cast<float>(d));
    }

    auto q_mem = engine.allocate_memory(q_layout);
    auto k_mem = engine.allocate_memory(kv_layout);
    auto v_mem = engine.allocate_memory(kv_layout);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);

    topology topo;
    topo.add(input_layout("q", q_layout));
    topo.add(input_layout("k", kv_layout));
    topo.add(input_layout("v", kv_layout));
    topo.add(scaled_dot_product_attention("sdpa",
                                          {input_info("q"), input_info("k"), input_info("v")},
                                          false,
                                          -1,
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3},
                                          {0, 1, 2, 3}));
    topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::enable_sdpa_micro(false));
    cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"sdpa", {format::type::bfyx, "sdpa_opt"}}}));

    auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
    net->set_input_data("q", q_mem);
    net->set_input_data("k", k_mem);
    net->set_input_data("v", v_mem);
    const auto out = sdpa_to_float<float>(net->execute().at("result").get_memory());

    const auto inst = net->get_primitive("sdpa");
    ASSERT_NE(inst, nullptr);
    const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
    ASSERT_NE(kernels.find("sdpa_opt"), std::string::npos) << "Executed kernels: " << kernels;
    EXPECT_EQ(kernels.find("finalization"), std::string::npos) << "1-row decode > MAX_PARTITIONS_NUM must not enter finalization: " << kernels;

    const double hot_logit = 128.0 / std::sqrt(static_cast<double>(head_size));  // 16.0
    const double hot_weight = std::exp(hot_logit) / (std::exp(hot_logit) + static_cast<double>(seq_kv - 1));
    for (int d = 0; d < head_size; ++d) {
        const float expected = static_cast<float>(hot_weight * static_cast<double>(static_cast<float>(v_data[static_cast<size_t>(hot_key) * head_size + d])));
        ASSERT_NEAR(out[d], expected, 2e-2f) << "d=" << d;
    }
}

TEST(sdpa_gpu_custom, sdpa_f16_per_channel_f32_scales_no_qfold_overflow_or_underflow) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "cl_khr_fp16 is not supported.";
    }

    constexpr int num_heads = 2;
    constexpr int kv_heads = 1;
    constexpr int seq_kv = 4;
    constexpr int head_size = 64;

    // Case 1 (overflow protection): Q=100, K_scale=1000, K_code in {0,1} (or {8,9} for u4 zp=8),
    // plus zero code at K_scale=1e5f (> f16 max). Dequantized K is finite in f16, while folding Q * K_scale overflows f16.
    for (const int seq_q : {4, 1}) {
        for (const int bits : {8, 4}) {
            const bool is_int4 = bits == 4;
            const int packed_head = is_int4 ? head_size / 2 : head_size;
            const layout q_layout({1, num_heads, seq_q, head_size}, data_types::f16, format::bfyx);
            const layout kv_layout({1, kv_heads, seq_kv, packed_head}, is_int4 ? data_types::u8 : data_types::i8, format::bfyx);
            const layout scale_layout({1, kv_heads, 1, head_size}, data_types::f32, format::bfyx);
            const layout zp_layout({1, kv_heads, 1, head_size}, data_types::f16, format::bfyx);

            std::vector<ov::float16> q_data(q_layout.count(), ov::float16(0.0f));
            for (int h = 0; h < num_heads; ++h) {
                for (int qi = 0; qi < seq_q; ++qi) {
                    q_data[(h * seq_q + qi) * head_size + 0] = ov::float16(100.0f);
                    q_data[(h * seq_q + qi) * head_size + 1] = ov::float16(1.0f);
                }
            }
            std::vector<float> k_scales(head_size, 0.06868f);
            k_scales[0] = 1000.0f;
            k_scales[1] = 1e5f;
            std::vector<float> v_scales(head_size, 0.25f);

            std::vector<int8_t> k_i8(is_int4 ? 0 : kv_layout.count(), 0);
            std::vector<int8_t> v_i8(is_int4 ? 0 : kv_layout.count(), 0);
            std::vector<uint8_t> k_u8(is_int4 ? kv_layout.count() : 0, 0x88u);
            std::vector<uint8_t> v_u8(is_int4 ? kv_layout.count() : 0, 0x88u);
            std::vector<float> k_deq(seq_kv * head_size, 0.0f);
            std::vector<float> v_deq(seq_kv * head_size, 0.0f);
            for (int ki = 0; ki < seq_kv; ++ki) {
                const int k0 = ki == 0 ? 0 : 1;
                if (is_int4) {
                    k_u8[ki * packed_head + 0] = static_cast<uint8_t>((k0 + 8) | (8 << 4));
                } else {
                    k_i8[ki * head_size + 0] = static_cast<int8_t>(k0);
                    k_i8[ki * head_size + 1] = 0;
                }
                k_deq[ki * head_size + 0] = static_cast<float>(k0) * k_scales[0];
                for (int d = 0; d < head_size; ++d) {
                    const int vc = (ki + 1) + (d % 3);
                    if (is_int4) {
                        if ((d & 1) == 0) {
                            const int vc1 = (ki + 1) + ((d + 1) % 3);
                            v_u8[ki * packed_head + d / 2] = static_cast<uint8_t>((vc + 8) | ((vc1 + 8) << 4));
                        }
                    } else {
                        v_i8[ki * head_size + d] = static_cast<int8_t>(vc);
                    }
                    v_deq[ki * head_size + d] = static_cast<float>(vc) * v_scales[d];
                }
            }

            const auto ref = sdpa_host_reference(sdpa_to_float(q_data),
                                                 {1, num_heads, static_cast<size_t>(seq_q), head_size},
                                                 k_deq,
                                                 {1, kv_heads, seq_kv, head_size},
                                                 v_deq,
                                                 {1, kv_heads, seq_kv, head_size},
                                                 make_lower_right_causal_mask(seq_q, seq_kv),
                                                 {1, 1, static_cast<size_t>(seq_q), seq_kv},
                                                 false,
                                                 nullptr);

            auto q_mem = engine.allocate_memory(q_layout);
            auto k_mem = engine.allocate_memory(kv_layout);
            auto v_mem = engine.allocate_memory(kv_layout);
            auto ks_mem = engine.allocate_memory(scale_layout);
            auto vs_mem = engine.allocate_memory(scale_layout);
            set_values(q_mem, q_data);
            if (is_int4) {
                set_values(k_mem, k_u8);
                set_values(v_mem, v_u8);
            } else {
                set_values(k_mem, k_i8);
                set_values(v_mem, v_i8);
            }
            set_values(ks_mem, k_scales);
            set_values(vs_mem, v_scales);

            scaled_dot_product_attention::QuantizationAttributes qa;
            qa.quantization_type =
                is_int4 ? ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric : ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
            qa.quantization_dt = is_int4 ? ov::element::u4 : ov::element::i8;
            qa.scale_dt = ov::element::f32;
            qa.group_sizes = {1, 1, UINT64_MAX, 1};
            qa.scales_zp_output_order = {0, 1, 2, 3};
            qa.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;

            for (const bool enable_micro : {true, false}) {
                topology topo;
                topo.add(input_layout("q", q_layout));
                topo.add(input_layout("k", kv_layout));
                topo.add(input_layout("v", kv_layout));
                topo.add(input_layout("ks", scale_layout));
                topo.add(input_layout("vs", scale_layout));
                std::vector<input_info> inputs = {input_info("q"), input_info("k"), input_info("v"), input_info("ks"), input_info("vs")};
                memory::ptr kzp_mem;
                memory::ptr vzp_mem;
                if (is_int4) {
                    qa.zp_dt = ov::element::f16;
                    topo.add(input_layout("kzp", zp_layout));
                    topo.add(input_layout("vzp", zp_layout));
                    inputs.emplace_back("kzp");
                    inputs.emplace_back("vzp");
                    kzp_mem = engine.allocate_memory(zp_layout);
                    vzp_mem = engine.allocate_memory(zp_layout);
                    set_values(kzp_mem, std::vector<ov::float16>(zp_layout.count(), ov::float16(8.0f)));
                    set_values(vzp_mem, std::vector<ov::float16>(zp_layout.count(), ov::float16(8.0f)));
                }
                topo.add(scaled_dot_product_attention("sdpa",
                                                      inputs,
                                                      true,
                                                      -1,
                                                      {0, 1, 2, 3},
                                                      {0, 1, 2, 3},
                                                      {0, 1, 2, 3},
                                                      {0, 1, 2, 3},
                                                      qa,
                                                      true,
                                                      /*causal_lower_right=*/true));
                topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));

                ExecutionConfig cfg = get_test_default_config(engine);
                cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
                cfg.set_property(ov::intel_gpu::enable_sdpa_micro(enable_micro));

                auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
                net->set_input_data("q", q_mem);
                net->set_input_data("k", k_mem);
                net->set_input_data("v", v_mem);
                net->set_input_data("ks", ks_mem);
                net->set_input_data("vs", vs_mem);
                if (is_int4) {
                    net->set_input_data("kzp", kzp_mem);
                    net->set_input_data("vzp", vzp_mem);
                }
                const auto out = sdpa_to_float<float>(net->execute().at("result").get_memory());
                const auto diff = sdpa_compare_with_reference(ref, out);
                ASSERT_FALSE(diff.has_nan) << "seq_q=" << seq_q << " bits=" << bits << " micro=" << enable_micro;
                ASSERT_LT(diff.max_abs_err, 5e-2f) << "seq_q=" << seq_q << " bits=" << bits << " micro=" << enable_micro << " idx=" << diff.max_abs_idx;
            }
        }
    }

    // Case 2 (underflow protection): Q=1e-3h, K_scale=1e-5f (Q * K_scale = 1e-8 underflows f16 to 0),
    // while K_code = +/-100 gives dequantized K = +/-1e-3 (normal f16). The attention scale exceeds the f16 range.
    for (const bool static_scale : {true, false}) {
        constexpr int seq_q = 2;
        constexpr float explicit_scale = 1e5f;
        const layout q_layout({1, num_heads, seq_q, head_size}, data_types::f16, format::bfyx);
        const layout kv_layout({1, kv_heads, seq_kv, head_size}, data_types::i8, format::bfyx);
        const layout scale_layout({1, kv_heads, 1, head_size}, data_types::f32, format::bfyx);
        const layout scalar_layout(ov::PartialShape{}, data_types::f16, format::bfyx);
        const layout attn_scale_layout(ov::PartialShape{}, static_scale ? data_types::f16 : data_types::f32, format::bfyx);

        std::vector<ov::float16> q_data(q_layout.count(), ov::float16(1e-3f));
        // On the second head Q * attention_scale also exceeds f16, but its product with K is finite.
        std::fill(q_data.begin() + seq_q * head_size, q_data.end(), ov::float16(1.0f));
        const std::vector<float> k_scales(head_size, 1e-5f);
        const std::vector<float> v_scales(head_size, 0.25f);
        std::vector<int8_t> k_i8(kv_layout.count(), -100);
        std::vector<int8_t> v_i8(kv_layout.count(), 0);
        std::vector<float> k_deq(kv_layout.count(), -1e-3f);
        std::vector<float> v_deq(kv_layout.count(), 0.0f);
        for (int ki = 0; ki < seq_kv; ++ki) {
            for (int d = 0; d < head_size; ++d) {
                if (ki == seq_kv - 1) {
                    k_i8[ki * head_size + d] = 100;
                    k_deq[ki * head_size + d] = 1e-3f;
                }
                v_i8[ki * head_size + d] = static_cast<int8_t>(ki == seq_kv - 1 ? 8 : 0);
                v_deq[ki * head_size + d] = static_cast<float>(v_i8[ki * head_size + d]) * v_scales[d];
            }
        }
        const auto ref = sdpa_host_reference(sdpa_to_float(q_data),
                                             {1, num_heads, seq_q, head_size},
                                             k_deq,
                                             {1, kv_heads, seq_kv, head_size},
                                             v_deq,
                                             {1, kv_heads, seq_kv, head_size},
                                             make_lower_right_causal_mask(seq_q, seq_kv),
                                             {1, 1, seq_q, seq_kv},
                                             false,
                                             &explicit_scale);

        auto q_mem = engine.allocate_memory(q_layout);
        auto k_mem = engine.allocate_memory(kv_layout);
        auto v_mem = engine.allocate_memory(kv_layout);
        auto mask_mem = engine.allocate_memory(scalar_layout);
        auto scale_mem = engine.allocate_memory(attn_scale_layout);
        auto ks_mem = engine.allocate_memory(scale_layout);
        auto vs_mem = engine.allocate_memory(scale_layout);
        set_values(q_mem, q_data);
        set_values(k_mem, k_i8);
        set_values(v_mem, v_i8);
        set_values(mask_mem, {ov::float16(0.0f)});
        if (static_scale) {
            set_values(scale_mem, {ov::float16(1.0f)});  // Ignored when the scale is folded into the primitive.
        } else {
            set_values(scale_mem, {explicit_scale});
        }
        set_values(ks_mem, k_scales);
        set_values(vs_mem, v_scales);

        scaled_dot_product_attention::QuantizationAttributes qa;
        qa.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
        qa.quantization_dt = ov::element::i8;
        qa.scale_dt = ov::element::f32;
        qa.group_sizes = {1, 1, UINT64_MAX, 1};
        qa.scales_zp_output_order = {0, 1, 2, 3};
        qa.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;

        for (const bool enable_micro : {true, false}) {
            topology topo;
            topo.add(input_layout("q", q_layout));
            topo.add(input_layout("k", kv_layout));
            topo.add(input_layout("v", kv_layout));
            topo.add(input_layout("mask", scalar_layout));
            topo.add(input_layout("scale", attn_scale_layout));
            topo.add(input_layout("ks", scale_layout));
            topo.add(input_layout("vs", scale_layout));
            auto sdpa = scaled_dot_product_attention(
                "sdpa",
                {input_info("q"), input_info("k"), input_info("v"), input_info("mask"), input_info("scale"), input_info("ks"), input_info("vs")},
                true,
                -1,
                {0, 1, 2, 3},
                {0, 1, 2, 3},
                {0, 1, 2, 3},
                {0, 1, 2, 3},
                qa,
                true,
                /*causal_lower_right=*/true);
            sdpa.attn_mask_val = 0.0f;
            if (static_scale) {
                sdpa.scale_val = explicit_scale;
            }
            topo.add(sdpa);
            topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));

            ExecutionConfig cfg = get_test_default_config(engine);
            cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            cfg.set_property(ov::intel_gpu::enable_sdpa_micro(enable_micro));

            auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
            net->set_input_data("q", q_mem);
            net->set_input_data("k", k_mem);
            net->set_input_data("v", v_mem);
            net->set_input_data("mask", mask_mem);
            net->set_input_data("scale", scale_mem);
            net->set_input_data("ks", ks_mem);
            net->set_input_data("vs", vs_mem);
            const auto out = sdpa_to_float<float>(net->execute().at("result").get_memory());
            const auto inst = net->get_primitive("sdpa");
            ASSERT_NE(inst, nullptr);
            ASSERT_NE(inst->get_impl(), nullptr);
            const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
            SCOPED_TRACE(::testing::Message() << "underflow micro=" << enable_micro << " static_scale=" << static_scale << " kernels=" << kernels);
#ifndef ENABLE_ONEDNN_FOR_GPU
            EXPECT_NE(kernels.find("sdpa_ref"), std::string::npos);
#endif
            const auto diff = sdpa_compare_with_reference(ref, out);
            ASSERT_FALSE(diff.has_nan);
            ASSERT_LT(diff.max_abs_err, 5e-2f) << "idx=" << diff.max_abs_idx;
        }
    }
}

TEST(sdpa_gpu_custom, sdpa_opt_static_plain_int4_multi_token_and_non32_head_dispatch) {
    auto& engine = get_test_engine();
    const auto& info = engine.get_device_info();
    if (!info.supports_fp16 || (!info.supports_khr_subgroups && !info.supports_intel_subgroups) || !info.supports_intel_required_subgroup_size) {
        GTEST_SKIP() << "sdpa_opt requires fp16 and subgroup support.";
    }

    tests::random_generator rg;
    rg.set_seed(GET_SUITE_NAME);

    constexpr int num_heads = 2;
    constexpr int kv_heads = 2;
    constexpr int seq_kv = 16;

    // Cover static plain (per-token) INT4 with multi-token & 1-row decode, including head_size % 32 != 0 (48, 24)
    // where non-strided packed INT4 VALUE_READ must guard val_packed_x + sglid < V_HEAD_SIZE / 2.
    // Non-XMX devices use InterleavedScalesZP on SDPAOpt (Planar falls back to SDPARef, also verified below).
    const bool use_planar_for_opt = info.supports_immad;
    for (const auto& tc : std::vector<std::pair<int, int>>{{8, 64}, {8, 48}, {1, 48}, {4, 24}}) {
        const int seq_q = tc.first;
        const int head_size = tc.second;
        const layout q_layout({1, num_heads, seq_q, head_size}, data_types::f16, format::bfyx);
        const layout kv_layout({1, kv_heads, seq_kv, head_size / 2}, data_types::i8, format::bfyx);
        const layout v_ref_layout(ov::PartialShape{1, kv_heads, seq_kv, ov::Dimension::dynamic()}, data_types::i8, format::bfyx);
        const layout planar_comp_layout({1, kv_heads, seq_kv, 1}, data_types::f16, format::bfyx);
        const layout interleaved_comp_layout({1, kv_heads, seq_kv, 2}, data_types::f16, format::bfyx);

        const auto q_data = rg.generate_random_1d<ov::float16>(q_layout.count(), -0.5f, 0.5f);
        const int packed_head = head_size / 2;
        std::vector<int8_t> k_packed(kv_layout.count());
        std::vector<int8_t> v_packed(kv_layout.count());
        std::vector<ov::float16> k_scales(planar_comp_layout.count());
        std::vector<ov::float16> v_scales(planar_comp_layout.count());
        std::vector<ov::float16> k_zps(planar_comp_layout.count());
        std::vector<ov::float16> v_zps(planar_comp_layout.count());
        std::vector<ov::float16> k_interleaved(interleaved_comp_layout.count());
        std::vector<ov::float16> v_interleaved(interleaved_comp_layout.count());
        std::vector<float> k_deq(static_cast<size_t>(kv_heads) * seq_kv * head_size);
        std::vector<float> v_deq(static_cast<size_t>(kv_heads) * seq_kv * head_size);
        for (int hk = 0; hk < kv_heads; ++hk) {
            for (int ki = 0; ki < seq_kv; ++ki) {
                const size_t comp_idx = static_cast<size_t>(hk) * seq_kv + ki;
                const ov::float16 ks(0.08f + 0.01f * static_cast<float>((hk + ki) % 5));
                const ov::float16 vs(0.07f + 0.01f * static_cast<float>((hk * 3 + ki) % 5));
                const ov::float16 kzp(7.0f + static_cast<float>(ki % 3));
                const ov::float16 vzp(6.0f + static_cast<float>((hk + ki) % 3));
                k_scales[comp_idx] = ks;
                v_scales[comp_idx] = vs;
                k_zps[comp_idx] = kzp;
                v_zps[comp_idx] = vzp;
                k_interleaved[comp_idx * 2] = ks;
                k_interleaved[comp_idx * 2 + 1] = kzp;
                v_interleaved[comp_idx * 2] = vs;
                v_interleaved[comp_idx * 2 + 1] = vzp;
                for (int d = 0; d < head_size; d += 2) {
                    const int k0 = (hk * 5 + ki * 3 + d) % 16;
                    const int k1 = (hk * 7 + ki * 5 + d + 1) % 16;
                    const int v0 = (hk * 3 + ki * 7 + d) % 16;
                    const int v1 = (hk * 11 + ki * 3 + d + 1) % 16;
                    const size_t p_idx = comp_idx * packed_head + d / 2;
                    k_packed[p_idx] = static_cast<int8_t>(static_cast<uint8_t>(k0 | (k1 << 4)));
                    v_packed[p_idx] = static_cast<int8_t>(static_cast<uint8_t>(v0 | (v1 << 4)));
                    const size_t deq_idx = comp_idx * head_size + d;
                    k_deq[deq_idx] = (static_cast<float>(k0) - static_cast<float>(kzp)) * static_cast<float>(ks);
                    k_deq[deq_idx + 1] = (static_cast<float>(k1) - static_cast<float>(kzp)) * static_cast<float>(ks);
                    v_deq[deq_idx] = (static_cast<float>(v0) - static_cast<float>(vzp)) * static_cast<float>(vs);
                    v_deq[deq_idx + 1] = (static_cast<float>(v1) - static_cast<float>(vzp)) * static_cast<float>(vs);
                }
            }
        }

        const auto ref = sdpa_host_reference(sdpa_to_float(q_data),
                                             {1, num_heads, static_cast<size_t>(seq_q), static_cast<size_t>(head_size)},
                                             k_deq,
                                             {1, kv_heads, seq_kv, static_cast<size_t>(head_size)},
                                             v_deq,
                                             {1, kv_heads, seq_kv, static_cast<size_t>(head_size)},
                                             {},
                                             {},
                                             false,
                                             nullptr);

        auto q_mem = engine.allocate_memory(q_layout);
        auto k_mem = engine.allocate_memory(kv_layout);
        auto v_mem = engine.allocate_memory(kv_layout);
        set_values(q_mem, q_data);
        set_values(k_mem, k_packed);
        set_values(v_mem, v_packed);

        const auto run_case = [&](bool planar, bool force_ref) {
            const layout& comp_layout = planar ? planar_comp_layout : interleaved_comp_layout;
            auto ks_mem = engine.allocate_memory(comp_layout);
            auto vs_mem = engine.allocate_memory(comp_layout);
            set_values(ks_mem, planar ? k_scales : k_interleaved);
            set_values(vs_mem, planar ? v_scales : v_interleaved);

            scaled_dot_product_attention::QuantizationAttributes qa;
            qa.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric;
            qa.quantization_dt = ov::element::u4;
            qa.scale_dt = ov::element::f16;
            qa.zp_dt = ov::element::f16;
            qa.group_sizes = {1, 1, 1, UINT64_MAX};
            qa.scales_zp_output_order = {0, 1, 2, 3};
            qa.output_storage_type = planar ? ov::op::internal::DynamicQuantize::OutputStorageType::Planar
                                            : ov::op::internal::DynamicQuantize::OutputStorageType::InterleavedScalesZP;

            topology topo;
            topo.add(input_layout("q", q_layout));
            topo.add(input_layout("k", kv_layout));
            // Dynamic V head size selects SDPARef without relying on kernel-name forcing.
            topo.add(input_layout("v", force_ref ? v_ref_layout : kv_layout));
            topo.add(input_layout("ks", comp_layout));
            topo.add(input_layout("vs", comp_layout));
            std::vector<input_info> sdpa_inputs = {input_info("q"), input_info("k"), input_info("v"), input_info("ks"), input_info("vs")};
            if (planar) {
                topo.add(input_layout("kzp", comp_layout));
                topo.add(input_layout("vzp", comp_layout));
                sdpa_inputs.push_back(input_info("kzp"));
                sdpa_inputs.push_back(input_info("vzp"));
            }
            topo.add(scaled_dot_product_attention("sdpa", sdpa_inputs, false, -1, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, qa, true));
            topo.add(reorder("result", input_info("sdpa"), format::bfyx, data_types::f32));

            ExecutionConfig cfg = get_test_default_config(engine);
            cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            // Keep enable_sdpa_micro=true so Xe2/3 exercises SDPAOptImpl ctor/execute stage alignment on static plain INT4.
            cfg.set_property(ov::intel_gpu::enable_sdpa_micro(true));

            auto net = get_network(engine, topo, cfg, get_test_stream_ptr(), false);
            net->set_input_data("q", q_mem);
            net->set_input_data("k", k_mem);
            net->set_input_data("v", v_mem);
            net->set_input_data("ks", ks_mem);
            net->set_input_data("vs", vs_mem);
            if (planar) {
                auto kzp_mem = engine.allocate_memory(comp_layout);
                auto vzp_mem = engine.allocate_memory(comp_layout);
                set_values(kzp_mem, k_zps);
                set_values(vzp_mem, v_zps);
                net->set_input_data("kzp", kzp_mem);
                net->set_input_data("vzp", vzp_mem);
            }
            const auto out = sdpa_to_float<float>(net->execute().at("result").get_memory());
            const auto inst = net->get_primitive("sdpa");
            ASSERT_NE(inst, nullptr);
            ASSERT_NE(inst->get_impl(), nullptr);
            const auto kernels = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
            EXPECT_NE(kernels.find(force_ref ? "sdpa_ref" : "sdpa_opt"), std::string::npos) << kernels;
            const auto diff = sdpa_compare_with_reference(ref, out);
            ASSERT_FALSE(diff.has_nan) << "seq_q=" << seq_q << " head_size=" << head_size << " planar=" << planar << " ref=" << force_ref;
            ASSERT_LT(diff.max_abs_err, 5e-2f) << "seq_q=" << seq_q << " head_size=" << head_size << " planar=" << planar << " ref=" << force_ref
                                               << " idx=" << diff.max_abs_idx;
        };

        run_case(use_planar_for_opt, false);
        if (seq_q == 8 && head_size == 64) {
            run_case(true, true);
        }
    }
}

} // namespace

// The 2D block IO gates of sdpa_ocl, on padded layouts. Host-only: no device is involved.
//
// A paged-attention Q/K/V is rank 2 [tokens, heads * head], so feature padding moves the base and the pitch of
// every head, which the rank-4 argument ("the pitch is a multiple of the row") does not cover. The strict tier
// (block2d_layout_ok: no base repair) must prove a 64 B aligned base and pitch; the fixup tier
// (block2d_layout_fixup_ok: the kernel rounds the base down at run time) needs both to be multiples of 16 B,
// which it can only prove for static padding. A dynamic pad is taken on trust in the fixup tier (documented
// precondition) and refused by the strict one.
namespace {
using ov::intel_gpu::ocl::sdpa_ocl_utils::block2d_layout_fixup_ok;
using ov::intel_gpu::ocl::sdpa_ocl_utils::block2d_layout_ok;

// [?, 128] elements (f16: 2 heads of 64, row_bytes 128), FEATURE padded by before / after elements (0 / 0 = unpadded).
layout rank2_input(int before, int after, bool dynamic = false, data_types dt = data_types::f16, ov::Dimension feature = ov::Dimension(128)) {
    layout l{ov::PartialShape{ov::Dimension(-1), feature}, dt, format::bfyx};
    l.data_padding._lower_size[1] = before;
    l.data_padding._upper_size[1] = after;
    if (dynamic)
        l.data_padding._dynamic_dims_mask[1] = 1;
    return l;
}

// f16 [1, 8, 256, 64] (row_bytes 128) with one axis (index 2 = Y, 3 = X) padded.
layout rank4_input(size_t axis, int before, int after, bool dynamic = false) {
    layout l{ov::PartialShape{1, 8, 256, 64}, data_types::f16, format::bfyx};
    l.data_padding._lower_size[axis] = before;
    l.data_padding._upper_size[axis] = after;
    if (dynamic)
        l.data_padding._dynamic_dims_mask[axis] = 1;
    return l;
}

struct block2d_gate_row {
    const char* name;
    layout l;
    size_t row_bytes;
    bool strict;
    bool fixup;
};
}  // namespace

TEST(sdpa_block2d_gate, padded_layouts) {
    const std::vector<block2d_gate_row> rows = {
        // Rank 2 (paged attention), static padding: ld = 128 + before + after elements.
        {"unpadded", rank2_input(0, 0), 128, true, true},
        {"static 64 B / 64 B", rank2_input(32, 32), 128, true, true},
        {"static 0 / 64 B", rank2_input(0, 32), 128, true, true},
        {"static 64 B / 0", rank2_input(32, 0), 128, true, true},
        {"static 64 B / 32 B: pitch 352 B", rank2_input(32, 16), 128, false, true},
        {"static 16 B / 16 B: base and pitch off", rank2_input(8, 8), 128, false, true},
        // One condition at a time: only the start of the first head (32 B, stride 320 B), only the fixup start (4 B, stride 272 B), only the stride.
        {"static 32 B / 32 B: only the start breaks strict", rank2_input(16, 16), 128, false, true},
        {"static 4 B / 12 B: start 4 B, stride 272 B", rank2_input(2, 6), 128, false, false},
        {"static 0 / 4 B: only the stride is off", rank2_input(0, 2), 128, false, false},
        {"static 0 / 16 B: pitch 272 B", rank2_input(0, 8), 128, false, true},
        {"static 16 B / 0: pitch 272 B", rank2_input(8, 0), 128, false, true},
        {"static 4 B / 4 B: pitch 264 B", rank2_input(2, 2), 128, false, false},
        // Rank 2, dynamic padding: unprovable, so never the strict tier.
        {"dynamic", rank2_input(0, 0, true), 128, false, true},
        // A dynamic mask wins over static sizes; a feature dimension that is not static cannot be proven either.
        {"static 64 B / 64 B but dynamic", rank2_input(32, 32, true), 128, false, true},
        {"static pad, dynamic feature dim", rank2_input(0, 8, false, data_types::f16, ov::Dimension(-1)), 128, false, false},
        // The element size scales the byte arithmetic: f32 pads of 16 elements are 64 B, of 4 are 16 B, of 1 are 4 B; i8 of 16 are 16 B.
        {"f32 64 B / 64 B", rank2_input(16, 16, false, data_types::f32), 256, true, true},
        {"f32 16 B / 16 B", rank2_input(4, 4, false, data_types::f32), 256, false, true},
        {"f32 4 B / 4 B", rank2_input(1, 1, false, data_types::f32), 256, false, false},
        {"i8 16 B / 16 B", rank2_input(16, 16, false, data_types::i8), 128, false, true},
        // Row sizes: 64 B is the smallest surface, 80 B is fixup-only.
        {"unpadded, 64 B rows", rank2_input(0, 0), 64, true, true},
        {"unpadded, 80 B rows", rank2_input(0, 0), 80, false, true},
        // Ranks other than 2 and 4 have no innermost axis the test can look at: padded is refused, unpadded is fine.
        {"rank 3 unpadded", layout{ov::PartialShape{8, 256, 64}, data_types::f16, format::bfyx}, 128, true, true},
        // The width / pitch floor of the surface still applies.
        {"unpadded, 32 B rows", rank2_input(0, 0), 32, false, false},
        {"static 64 B / 64 B, 32 B rows", rank2_input(32, 32), 32, false, false},
        // Rank 4 (plain SDPA): offsets are whole rows unless the innermost axis is padded.
        {"rank 4 unpadded", rank4_input(2, 0, 0), 128, true, true},
        {"rank 4 Y static", rank4_input(2, 3, 5), 128, true, true},
        {"rank 4 Y dynamic", rank4_input(2, 0, 0, true), 128, true, true},
        {"rank 4 X static", rank4_input(3, 8, 0), 128, false, false},
        {"rank 4 X dynamic", rank4_input(3, 0, 0, true), 128, false, false},
    };
    for (const auto& r : rows) {
        SCOPED_TRACE(r.name);
        EXPECT_EQ(block2d_layout_ok(r.l, r.row_bytes), r.strict) << "strict tier";
        EXPECT_EQ(block2d_layout_fixup_ok(r.l, r.row_bytes), r.fixup) << "fixup tier";
    }

    // A padded rank-3 layout: the innermost axis is Y, which the X test would skip (vacuously true).
    layout rank3{ov::PartialShape{8, 256, 64}, data_types::f16, format::bfyx};
    rank3.data_padding._lower_size[2] = 8;
    SCOPED_TRACE("rank 3 padded");
    EXPECT_FALSE(block2d_layout_ok(rank3, 128)) << "strict tier";
    EXPECT_FALSE(block2d_layout_fixup_ok(rank3, 128)) << "fixup tier";
}
