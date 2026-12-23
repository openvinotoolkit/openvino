// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/paged_attention.hpp>
#include <intel_gpu/primitives/permute.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/scaled_dot_product_attention.hpp>
#include <intel_gpu/primitives/vl_sdpa.hpp>
#include <intel_gpu/runtime/debug_configuration.hpp>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include "common_utils/device_queries.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/transformations_pipeline.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/util/file_util.hpp"
#include "ov_ops/vl_sdpa.hpp"
#include "random_generator.hpp"
#include "scaled_dot_product_attention_inst.h"
#include "test_utils.h"
#include "vl_sdpa_inst.h"

using namespace cldnn;
using namespace ::tests;
namespace  {

// The CM tests pin the CM implementation: vl_sdpa may also be served by an OpenCL implementation, which must not
// make a CM test pass. format::any forces only the impl type and keeps the CM output format.
void force_cm_vlsdpa(ExecutionConfig& config, const primitive_id& id = "vlsdpa") {
    config.set_property(
        ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{id, ov::intel_gpu::ImplementationDesc{format::any, "", impl_types::cm}}}));
}

void expect_vlsdpa_impl_type(cldnn::network& net, impl_types expected, const primitive_id& id = "vlsdpa") {
    auto inst = net.get_primitive(id);
    ASSERT_NE(inst, nullptr);
    ASSERT_NE(inst->get_impl(), nullptr);
    ASSERT_NE(inst->get_impl()->m_manager, nullptr);
    EXPECT_EQ(inst->get_impl()->m_manager->get_impl_type(), expected);
}

struct vlsdpa_test_params {
    int32_t head_size;
    int32_t num_heads;
    std::vector<int32_t> cu_seqlens;

    vlsdpa_test_params(int h_size, int n_heads, std::vector<int32_t> _cu_seqlens)
        : head_size(h_size), num_heads(n_heads), cu_seqlens(_cu_seqlens) {}
};

struct cm_vlsdpa_gpu_test : public ::testing::TestWithParam<vlsdpa_test_params> {
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    void load_input(cldnn::memory::ptr mem, size_t idx) {
        auto shapes = mem->get_layout().get_shape();
        size_t size = ov::shape_size(shapes);
        auto input_data = rg.generate_random_1d<ov::float16>(size, -1.0f, 1.0f);
        set_values(mem, input_data);
    }

    void get_attention_mask(cldnn::memory::ptr mem, std::vector<int32_t> cu_seqlens) {
        const auto shapes = mem->get_layout().get_shape();
        const size_t size = ov::shape_size(shapes);
        const auto hidden_states_size = shapes.back();

        std::vector<ov::float16> attention_mask_data(size, -std::numeric_limits<ov::float16>::infinity());
        for (size_t i = 1; i < cu_seqlens.size(); ++i) {
            size_t start = cu_seqlens[i-1];
            size_t end = cu_seqlens[i];
            for (size_t row = start; row < end; ++row) {
                for (size_t col = start; col < end; ++col) {
                    attention_mask_data[row * hidden_states_size + col] = ov::float16(0.0f);
                }
            }
        }
        set_values(mem, attention_mask_data);
    }

    void get_cu_seqlens(cldnn::memory::ptr mem, std::vector<int32_t> cu_seqlens) {
        set_values(mem, cu_seqlens);
    }

    topology create_ref_topology(layout q_layout, layout k_layout, layout v_layout, layout attn_mask_layout) {
        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", k_layout));
        topo.add(input_layout("v", v_layout));
        topo.add(input_layout("attn", attn_mask_layout));  // "attention_mask"

        auto sdpa_prim = scaled_dot_product_attention("sdpa", {input_info("q"), input_info("k"), input_info("v"), input_info("attn")},
            false, -1, order_q, order_k, order_v, {0, 1, 2}, {}, false);
        topo.add(sdpa_prim);

        topo.add(permute("permute_o", input_info("sdpa"), order_o2));

        topo.add(reorder("result",input_info("permute_o"), format::bfyx, data_types::f16));
        return topo;
    };

    topology create_topology(layout q_layout, layout k_layout, layout v_layout, layout cu_seqlen_layout) {
        topology topo;
        topo.add(input_layout("q", q_layout));
        topo.add(input_layout("k", k_layout));
        topo.add(input_layout("v", v_layout));
        topo.add(input_layout("attn", cu_seqlen_layout));  // "cu_seqlens"

        auto vlsdpa_prim = vl_sdpa("vlsdpa", {input_info("q"), input_info("k"), input_info("v"), input_info("attn")},
            order_q, order_k, order_v, order_o);

        topo.add(vlsdpa_prim);
        topo.add(reorder("result",input_info("vlsdpa"), format::bfyx, data_types::f16));
        return topo;
    }

    // Build a Split(axis=1, num_splits=3) crop chain fanning a fused [L, 3*H, S]
    // parent into named "q"/"k"/"v" slices. Enabling optimize_data on the resulting
    // topology causes prepare_buffer_fusing to keep the crops in-place, so each
    // slice's runtime layout carries a non-zero linear_offset and the parent's row
    // pitch (3 * num_heads * head_size). This is exactly the discontinuous-token-axis
    // input shape that the CM vl_sdpa kernel's token_offset_{q,k,v} / {q,k,v}_token_pitch
    // scalars are designed to handle (see cm_sdpa_vlen.cm memory-layout contract).
    void add_qkv_split(topology& topo,
                       const primitive_id& fused_id,
                       const primitive_id& axis_data_id,
                       int32_t num_heads,
                       int32_t head_size) {
        const auto slice_shape = tensor(batch(1), feature(num_heads), spatial(head_size, 1));
        topo.add(crop("q", { input_info(fused_id), input_info(axis_data_id) },
                      slice_shape, tensor(feature(0 * num_heads)),
                      crop_ngraph_op_mode::split, 0, /*axis*/1, /*num_splits*/3));
        topo.add(crop("k", { input_info(fused_id), input_info(axis_data_id) },
                      slice_shape, tensor(feature(1 * num_heads)),
                      crop_ngraph_op_mode::split, 1, /*axis*/1, /*num_splits*/3));
        topo.add(crop("v", { input_info(fused_id), input_info(axis_data_id) },
                      slice_shape, tensor(feature(2 * num_heads)),
                      crop_ngraph_op_mode::split, 2, /*axis*/1, /*num_splits*/3));
    }

    topology create_ref_topology_fused(layout fused_layout,
                                       layout attn_mask_layout,
                                       memory::ptr axis_data_mem,
                                       int32_t num_heads,
                                       int32_t head_size) {
        topology topo;
        topo.add(input_layout("fused", fused_layout));
        topo.add(data("split_axis_ref", axis_data_mem));
        add_qkv_split(topo, "fused", "split_axis_ref", num_heads, head_size);

        topo.add(input_layout("attn", attn_mask_layout));  // "attention_mask"

        auto sdpa_prim = scaled_dot_product_attention("sdpa", {input_info("q"), input_info("k"), input_info("v"), input_info("attn")},
            false, -1, order_q, order_k, order_v, {0, 1, 2}, {}, false);
        topo.add(sdpa_prim);
        topo.add(permute("permute_o", input_info("sdpa"), order_o2));
        topo.add(reorder("result", input_info("permute_o"), format::bfyx, data_types::f16));
        return topo;
    }

    topology create_topology_fused(layout fused_layout,
                                   layout cu_seqlen_layout,
                                   memory::ptr axis_data_mem,
                                   int32_t num_heads,
                                   int32_t head_size) {
        topology topo;
        topo.add(input_layout("fused", fused_layout));
        topo.add(data("split_axis_opt", axis_data_mem));
        add_qkv_split(topo, "fused", "split_axis_opt", num_heads, head_size);

        topo.add(input_layout("attn", cu_seqlen_layout));  // "cu_seqlens"

        auto vlsdpa_prim = vl_sdpa("vlsdpa", {input_info("q"), input_info("k"), input_info("v"), input_info("attn")},
            order_q, order_k, order_v, order_o);
        topo.add(vlsdpa_prim);
        topo.add(reorder("result", input_info("vlsdpa"), format::bfyx, data_types::f16));
        return topo;
    }

    std::tuple<cldnn::memory::ptr, cldnn::network::ptr> run_network(topology& topo,
                                                                    cldnn::memory::ptr q_mem,
                                                                    cldnn::memory::ptr k_mem,
                                                                    cldnn::memory::ptr v_mem,
                                                                    cldnn::memory::ptr attn_mem,
                                                                    const bool is_caching_test,
                                                                    const bool is_vlsdpa = false) {
        auto& engine = get_test_engine();

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        if (is_vlsdpa)
            force_cm_vlsdpa(config);

        cldnn::network::ptr net = get_network(engine, topo, config, get_test_stream_ptr(), is_caching_test);

        net->set_input_data("q", q_mem);
        net->set_input_data("k", k_mem);
        net->set_input_data("v", v_mem);
        net->set_input_data("attn", attn_mem);

        auto outputs = net->execute();
        auto output = outputs.at("result").get_memory();
        return {output, net};
    }

    void execute(vlsdpa_test_params& p, const bool is_caching_test = false) {
        const auto head_size = p.head_size;
        const auto num_heads = p.num_heads;
        const auto cu_seqlens = p.cu_seqlens;
        const auto cumsum = cu_seqlens.back();
        const auto seq_length_q = cumsum;
        const auto seq_length_kv = cumsum;

        assert(cu_seqlens.front() == 0);

        auto& engine = get_test_engine();

        // create topologies
        cldnn::layout q_dyn_layout({-1, num_heads, head_size}, data_types::f16, format::bfyx);
        cldnn::layout k_dyn_layout({-1, num_heads, head_size}, data_types::f16, format::bfyx);
        cldnn::layout v_dyn_layout({-1, num_heads, head_size}, data_types::f16, format::bfyx);
        cldnn::layout attn_mask_dyn_layout({1, -1, -1}, data_types::f16, format::bfyx);
        cldnn::layout cu_seqlens_dyn_layout({-1}, data_types::i32, format::bfyx);

        topology ref_topo = create_ref_topology(q_dyn_layout, k_dyn_layout, v_dyn_layout, attn_mask_dyn_layout);
        topology opt_topo = create_topology(q_dyn_layout, k_dyn_layout, v_dyn_layout, cu_seqlens_dyn_layout);

        // allocate memories
        cldnn::layout q_static_layout({seq_length_q,  num_heads, head_size}, data_types::f16, format::bfyx);
        cldnn::layout k_static_layout({seq_length_kv, num_heads, head_size}, data_types::f16, format::bfyx);
        cldnn::layout v_static_layout({seq_length_kv, num_heads, head_size}, data_types::f16, format::bfyx);
        cldnn::layout attn_mask_static_layout({1, seq_length_q, seq_length_kv}, data_types::f16, format::bfyx);
        cldnn::layout cu_seqlens_static_layout({static_cast<ov::Dimension::value_type>(cu_seqlens.size())}, data_types::i32, format::bfyx);

        auto q_mem = engine.allocate_memory(q_static_layout);
        auto k_mem = engine.allocate_memory(k_static_layout);
        auto v_mem = engine.allocate_memory(v_static_layout);
        auto attn_mask_mem = engine.allocate_memory(attn_mask_static_layout);
        auto cu_seqlens_mem = engine.allocate_memory(cu_seqlens_static_layout);

        load_input(q_mem, 0);
        load_input(k_mem, 1);
        load_input(v_mem, 2);
        get_attention_mask(attn_mask_mem, cu_seqlens);
        get_cu_seqlens(cu_seqlens_mem, cu_seqlens);

        // execute networks
        auto [mem_ref_ptr, net_ref_ptr] = run_network(ref_topo,
                                        q_mem, k_mem, v_mem, attn_mask_mem,
                                        is_caching_test);
        auto [mem_opt_ptr, net_opt_ptr] = run_network(opt_topo, q_mem, k_mem, v_mem, cu_seqlens_mem, is_caching_test, /*is_vlsdpa=*/true);
        expect_vlsdpa_impl_type(*net_opt_ptr, impl_types::cm);

        // validate results
        cldnn::mem_lock<ov::float16, mem_lock_type::read> ref_data(mem_ref_ptr, get_test_stream());
        cldnn::mem_lock<ov::float16, mem_lock_type::read> opt_data(mem_opt_ptr, get_test_stream());
        {
            for (size_t idx = 0; idx < ref_data.size(); idx++) {
                ASSERT_FALSE(std::isnan(opt_data[idx]) || std::isnan(ref_data[idx])) << "NaN found at index " << idx;
            }
            auto ret = cosineSimilarity(ref_data, opt_data);
            ASSERT_GE(ret, 0.95f);
        }
    }

    void execute_fused_qkv(vlsdpa_test_params& p, const bool is_caching_test = false) {
        const auto head_size = p.head_size;
        const auto num_heads = p.num_heads;
        const auto cu_seqlens = p.cu_seqlens;
        const auto cumsum = cu_seqlens.back();
        const auto seq_length_q = cumsum;
        const auto seq_length_kv = cumsum;

        assert(cu_seqlens.front() == 0);

        auto& engine = get_test_engine();

        // Parent-layout dims: {L, 3*H, S}. After optimize_data-driven buffer fusing,
        // the three Split(axis=1, num_splits=3) crops become in-place views of this
        // parent, producing the discontinuous token-axis layout the CM kernel expects.
        const int32_t fused_feature = 3 * num_heads;
        cldnn::layout fused_dyn_layout({-1, fused_feature, head_size}, data_types::f16, format::bfyx);
        cldnn::layout attn_mask_dyn_layout({1, -1, -1}, data_types::f16, format::bfyx);
        cldnn::layout cu_seqlens_dyn_layout({-1}, data_types::i32, format::bfyx);

        // Split-axis constant shared by both topologies (Split expects axis as i64 scalar).
        auto axis_data_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
        set_values<int64_t>(axis_data_mem, {1});

        topology ref_topo = create_ref_topology_fused(fused_dyn_layout, attn_mask_dyn_layout,
                                                     axis_data_mem, num_heads, head_size);
        topology opt_topo = create_topology_fused(fused_dyn_layout, cu_seqlens_dyn_layout,
                                                  axis_data_mem, num_heads, head_size);

        // Concrete input allocations. The fused parent is filled once and reused by both
        // networks, so any output divergence isolates the vl_sdpa kernel's handling of
        // the non-zero token_offset_{q,k,v} / {q,k,v}_token_pitch scalar path.
        cldnn::layout fused_static_layout({seq_length_q, fused_feature, head_size}, data_types::f16, format::bfyx);
        cldnn::layout attn_mask_static_layout({1, seq_length_q, seq_length_kv}, data_types::f16, format::bfyx);
        cldnn::layout cu_seqlens_static_layout({static_cast<ov::Dimension::value_type>(cu_seqlens.size())}, data_types::i32, format::bfyx);

        auto fused_mem = engine.allocate_memory(fused_static_layout);
        auto attn_mask_mem = engine.allocate_memory(attn_mask_static_layout);
        auto cu_seqlens_mem = engine.allocate_memory(cu_seqlens_static_layout);

        load_input(fused_mem, 0);
        get_attention_mask(attn_mask_mem, cu_seqlens);
        get_cu_seqlens(cu_seqlens_mem, cu_seqlens);

        auto run = [&](topology& topo, cldnn::memory::ptr attn_mem, bool optimize) {
            ExecutionConfig config = get_test_default_config(engine);
            config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            // optimize=false keeps the reference crops materialized (contiguous Q/K/V).
            // optimize=true lets prepare_buffer_fusing fold the vl_sdpa crops in-place,
            // which is the whole point of this test.
            config.set_property(ov::intel_gpu::optimize_data(optimize));
            if (optimize)
                force_cm_vlsdpa(config);

            cldnn::network::ptr net = get_network(engine, topo, config, get_test_stream_ptr(), is_caching_test);
            net->set_input_data("fused", fused_mem);
            net->set_input_data("attn", attn_mem);

            auto outputs = net->execute();
            if (optimize)
                expect_vlsdpa_impl_type(*net, impl_types::cm);
            return outputs.at("result").get_memory();
        };

        auto mem_ref_ptr = run(ref_topo, attn_mask_mem, /*optimize=*/false);
        auto mem_opt_ptr = run(opt_topo, cu_seqlens_mem, /*optimize=*/true);

        cldnn::mem_lock<ov::float16, mem_lock_type::read> ref_data(mem_ref_ptr, get_test_stream());
        cldnn::mem_lock<ov::float16, mem_lock_type::read> opt_data(mem_opt_ptr, get_test_stream());
        for (size_t idx = 0; idx < ref_data.size(); idx++) {
            ASSERT_FALSE(std::isnan(opt_data[idx]) || std::isnan(ref_data[idx])) << "NaN found at index " << idx;
        }
        auto ret = cosineSimilarity(ref_data, opt_data);
        ASSERT_GE(ret, 0.95f);
    }

    static std::string
    PrintToStringParamName(const testing::TestParamInfo<vlsdpa_test_params>& info) {
        std::string result = "vlsdpa_gpu_test_" + std::to_string(info.param.head_size) + "_" +
               std::to_string(info.param.num_heads) + "_" +
               vec2str<int32_t>(info.param.cu_seqlens);

        return result;
    }

    static bool check_vlsdpa_available() {
        auto& engine = get_test_engine();
        ExecutionConfig config = get_test_default_config(engine);
        if (!cldnn::check_cm_jit_support(engine, config) || !engine.get_device_info().supports_immad) {
            return false;
        }

        return true;
    }

    const std::vector<int64_t> order_q = {1, 0, 2};
    const std::vector<int64_t> order_k = {1, 0, 2};
    const std::vector<int64_t> order_v = {1, 0, 2};
    const std::vector<int64_t> order_o = {1, 0, 2};
    const std::vector<uint16_t> order_o2 = {1, 0, 2};  // primitive permute constructor asks "ushort"
};

struct mixed_pitch_case_params {
    int32_t num_heads;
    int32_t head_size;
    std::vector<int32_t> cu_seqlens;
    int32_t q_lower_pad_heads;
    int32_t k_lower_pad_heads;
    int32_t v_lower_pad_heads;
};

static void run_mixed_pitch_case(const mixed_pitch_case_params& p,
                                 const bool strict_elementwise = false) {
    if (!cm_vlsdpa_gpu_test::check_vlsdpa_available())
        GTEST_SKIP();

    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    rg.set_seed(GET_SUITE_NAME);

    const int32_t H = p.num_heads;
    const int32_t S = p.head_size;
    const int32_t L = p.cu_seqlens.back();

    const std::vector<int64_t> order_q = {1, 0, 2};
    const std::vector<int64_t> order_k = {1, 0, 2};
    const std::vector<int64_t> order_v = {1, 0, 2};
    const std::vector<int64_t> order_o = {1, 0, 2};
    const std::vector<uint16_t> order_o2 = {1, 0, 2};

    layout q_dyn({-1, H, S}, data_types::f16, format::bfyx);
    layout k_dyn({-1, H, S}, data_types::f16, format::bfyx);
    layout v_dyn({-1, H, S}, data_types::f16, format::bfyx);
    layout attn_mask_dyn({1, -1, -1}, data_types::f16, format::bfyx);
    layout cu_dyn({-1}, data_types::i32, format::bfyx);

    layout q_static({L, H, S}, data_types::f16, format::bfyx);
    layout k_static({L, H, S}, data_types::f16, format::bfyx);
    layout v_static({L, H, S}, data_types::f16, format::bfyx);
    layout attn_mask_static({1, L, L}, data_types::f16, format::bfyx);
    layout cu_static({static_cast<ov::Dimension::value_type>(p.cu_seqlens.size())}, data_types::i32, format::bfyx);

    // Per-input lower feature padding emulates independent runtime base offsets / token pitches.
    layout q_padded_static({L, H, S}, data_types::f16, format::bfyx,
                           padding({0, p.q_lower_pad_heads, 0, 0}, {0, 0, 0, 0}));
    layout k_padded_static({L, H, S}, data_types::f16, format::bfyx,
                           padding({0, p.k_lower_pad_heads, 0, 0}, {0, 0, 0, 0}));
    layout v_padded_static({L, H, S}, data_types::f16, format::bfyx,
                           padding({0, p.v_lower_pad_heads, 0, 0}, {0, 0, 0, 0}));

    topology ref_topo;
    ref_topo.add(input_layout("q", q_dyn));
    ref_topo.add(input_layout("k", k_dyn));
    ref_topo.add(input_layout("v", v_dyn));
    ref_topo.add(input_layout("attn", attn_mask_dyn));
    ref_topo.add(scaled_dot_product_attention("sdpa",
                    {input_info("q"), input_info("k"), input_info("v"), input_info("attn")},
                    false, -1, order_q, order_k, order_v, {0, 1, 2}, {}, false));
    ref_topo.add(permute("permute_o", input_info("sdpa"), order_o2));
    ref_topo.add(reorder("result", input_info("permute_o"), format::bfyx, data_types::f16));

    topology opt_topo;
    opt_topo.add(input_layout("q_in", q_dyn));
    opt_topo.add(input_layout("k_in", k_dyn));
    opt_topo.add(input_layout("v_in", v_dyn));
    opt_topo.add(input_layout("attn", cu_dyn));

    const std::string q_name = p.q_lower_pad_heads > 0 ? "q_padded" : "q_in";
    const std::string k_name = p.k_lower_pad_heads > 0 ? "k_padded" : "k_in";
    const std::string v_name = p.v_lower_pad_heads > 0 ? "v_padded" : "v_in";

    if (p.q_lower_pad_heads > 0) {
        opt_topo.add(reorder("q_padded", input_info("q_in"), q_padded_static));
    }
    if (p.k_lower_pad_heads > 0) {
        opt_topo.add(reorder("k_padded", input_info("k_in"), k_padded_static));
    }
    if (p.v_lower_pad_heads > 0) {
        opt_topo.add(reorder("v_padded", input_info("v_in"), v_padded_static));
    }

    opt_topo.add(vl_sdpa("vlsdpa",
                    {input_info(q_name), input_info(k_name), input_info(v_name), input_info("attn")},
                    order_q, order_k, order_v, order_o));
    opt_topo.add(reorder("result", input_info("vlsdpa"), format::bfyx, data_types::f16));

    auto q_mem = engine.allocate_memory(q_static);
    auto k_mem = engine.allocate_memory(k_static);
    auto v_mem = engine.allocate_memory(v_static);
    auto attn_mask_mem = engine.allocate_memory(attn_mask_static);
    auto cu_mem = engine.allocate_memory(cu_static);

    auto q_data = rg.generate_random_1d<ov::float16>(L * H * S, -0.5f, 0.5f);
    auto k_data = rg.generate_random_1d<ov::float16>(L * H * S, -0.5f, 0.5f);
    auto v_data = rg.generate_random_1d<ov::float16>(L * H * S, -0.5f, 0.5f);
    set_values(q_mem, q_data);
    set_values(k_mem, k_data);
    set_values(v_mem, v_data);

    std::vector<ov::float16> attn_mask_data(static_cast<size_t>(L) * static_cast<size_t>(L), -std::numeric_limits<ov::float16>::infinity());
    for (size_t i = 1; i < p.cu_seqlens.size(); ++i) {
        size_t start = static_cast<size_t>(p.cu_seqlens[i - 1]);
        size_t end = static_cast<size_t>(p.cu_seqlens[i]);
        for (size_t r = start; r < end; ++r) {
            for (size_t c = start; c < end; ++c) {
                attn_mask_data[r * static_cast<size_t>(L) + c] = ov::float16(0.0f);
            }
        }
    }
    set_values(attn_mask_mem, attn_mask_data);
    set_values(cu_mem, p.cu_seqlens);

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto ref_net = get_network(engine, ref_topo, config, get_test_stream_ptr(), false);
    ref_net->set_input_data("q", q_mem);
    ref_net->set_input_data("k", k_mem);
    ref_net->set_input_data("v", v_mem);
    ref_net->set_input_data("attn", attn_mask_mem);
    auto ref_out = ref_net->execute().at("result").get_memory();

    ExecutionConfig opt_config = config;
    force_cm_vlsdpa(opt_config);
    auto opt_net = get_network(engine, opt_topo, opt_config, get_test_stream_ptr(), false);
    opt_net->set_input_data("q_in", q_mem);
    opt_net->set_input_data("k_in", k_mem);
    opt_net->set_input_data("v_in", v_mem);
    opt_net->set_input_data("attn", cu_mem);
    auto opt_out = opt_net->execute().at("result").get_memory();
    expect_vlsdpa_impl_type(*opt_net, impl_types::cm);

    const auto q_layout_runtime = opt_net->get_primitive(q_name)->get_output_layout();
    const auto k_layout_runtime = opt_net->get_primitive(k_name)->get_output_layout();
    const auto v_layout_runtime = opt_net->get_primitive(v_name)->get_output_layout();

    ASSERT_EQ(static_cast<int32_t>(q_layout_runtime.get_linear_offset()), p.q_lower_pad_heads * S);
    ASSERT_EQ(static_cast<int32_t>(k_layout_runtime.get_linear_offset()), p.k_lower_pad_heads * S);
    ASSERT_EQ(static_cast<int32_t>(v_layout_runtime.get_linear_offset()), p.v_lower_pad_heads * S);

    const int32_t expected_q_pitch = (p.q_lower_pad_heads + H) * S;
    const int32_t expected_k_pitch = (p.k_lower_pad_heads + H) * S;
    const int32_t expected_v_pitch = (p.v_lower_pad_heads + H) * S;
    ASSERT_EQ(static_cast<int32_t>(q_layout_runtime.get_pitches()[0]), expected_q_pitch);
    ASSERT_EQ(static_cast<int32_t>(k_layout_runtime.get_pitches()[0]), expected_k_pitch);
    ASSERT_EQ(static_cast<int32_t>(v_layout_runtime.get_pitches()[0]), expected_v_pitch);

    cldnn::mem_lock<ov::float16, mem_lock_type::read> ref_data(ref_out, get_test_stream());
    cldnn::mem_lock<ov::float16, mem_lock_type::read> opt_data(opt_out, get_test_stream());

    ASSERT_EQ(ref_data.size(), opt_data.size())
        << "Mismatched output element count between reference and VLSDPA paths";

    const float ref_magnitude = std::sqrt(std::inner_product(ref_data.begin(), ref_data.end(), ref_data.begin(), 0.0f));
    const float opt_magnitude = std::sqrt(std::inner_product(opt_data.begin(), opt_data.end(), opt_data.begin(), 0.0f));
    ASSERT_GT(ref_magnitude, 0.0f) << "Reference output has zero magnitude";
    ASSERT_GT(opt_magnitude, 0.0f) << "VLSDPA output has zero magnitude";

    float max_abs_diff = 0.0f;
    for (size_t idx = 0; idx < ref_data.size(); ++idx) {
        const float ref_val = static_cast<float>(ref_data[idx]);
        const float opt_val = static_cast<float>(opt_data[idx]);
        ASSERT_FALSE(std::isnan(ref_val) || std::isnan(opt_val)) << "NaN found at index " << idx;
        max_abs_diff = std::max(max_abs_diff, std::abs(ref_val - opt_val));
    }

    ASSERT_GE(cosineSimilarity(ref_data, opt_data), 0.95f);
    if (strict_elementwise) {
        ASSERT_LE(max_abs_diff, 0.10f) << "Max abs diff is too large for strict mixed-pitch check";
    }
}

TEST_P(cm_vlsdpa_gpu_test, basic) {
    if (!check_vlsdpa_available())
        GTEST_SKIP();

    auto p = GetParam();
    execute(p);
}

TEST_P(cm_vlsdpa_gpu_test, basic_caching) {
    if (!check_vlsdpa_available())
        GTEST_SKIP();

    auto p = GetParam();
    execute(p, true);
}

// Exercises the token_offset_{q,k,v} / {q,k,v}_token_pitch runtime scalars that
// the CM vl_sdpa kernel gained to handle discontinuous Q/K/V slices of a fused
// [L, 3*H, S] parent buffer (Split(axis=1, num_splits=3) with in-place buffer fusing).
TEST_P(cm_vlsdpa_gpu_test, discontinuous_qkv_fused) {
    if (!check_vlsdpa_available())
        GTEST_SKIP();

    auto p = GetParam();
    execute_fused_qkv(p);
}

TEST_P(cm_vlsdpa_gpu_test, discontinuous_qkv_fused_caching) {
    if (!check_vlsdpa_available())
        GTEST_SKIP();

    auto p = GetParam();
    execute_fused_qkv(p, true);
}

INSTANTIATE_TEST_SUITE_P(smoke_cm_vlsdpa_gpu_test,
    cm_vlsdpa_gpu_test,
    ::testing::Values(
        vlsdpa_test_params{64 /*head_size*/, 1 /*num_head*/, {0, 16} /*cu_seqlens*/},
        vlsdpa_test_params{72 /*head_size*/, 1 /*num_head*/, {0, 16} /*cu_seqlens*/},
        vlsdpa_test_params{128 /*head_size*/, 1 /*num_head*/, {0, 16} /*cu_seqlens*/},
        vlsdpa_test_params{64 /*head_size*/, 2 /*num_head*/, {0, 16} /*cu_seqlens*/},
        vlsdpa_test_params{72 /*head_size*/, 2 /*num_head*/, {0, 16} /*cu_seqlens*/},
        vlsdpa_test_params{64 /*head_size*/, 1 /*num_head*/, {0, 16, 32} /*cu_seqlens*/},
        vlsdpa_test_params{64 /*head_size*/, 2 /*num_head*/, {0, 16, 32} /*cu_seqlens*/},
        vlsdpa_test_params{72 /*head_size*/, 2 /*num_head*/, {0, 16, 32} /*cu_seqlens*/},
        vlsdpa_test_params{64 /*head_size*/, 2 /*num_head*/, {0, 3, 14, 31} /*cu_seqlens*/},
        vlsdpa_test_params{72 /*head_size*/, 2 /*num_head*/, {0, 3, 14, 31} /*cu_seqlens*/}
    ),
    cm_vlsdpa_gpu_test::PrintToStringParamName
);

TEST(cm_vlsdpa_gpu_test, unaligned_adjacent_subsequences) {
    // Adjacent subsequences whose lengths are not multiples of 8 or 16 exercise
    // row-limited stateless loads/stores on Xe1 and verify no cross-subsequence overwrite or leak.
    run_mixed_pitch_case({2 /*H*/, 64 /*S*/, {0, 3, 14, 31} /*cu_seqlens*/,
                          0 /*q_lower_pad_heads*/, 0 /*k_lower_pad_heads*/, 0 /*v_lower_pad_heads*/},
                         /*strict_elementwise=*/true);
    run_mixed_pitch_case({2 /*H*/, 72 /*S*/, {0, 3, 14, 31} /*cu_seqlens*/,
                          0 /*q_lower_pad_heads*/, 0 /*k_lower_pad_heads*/, 0 /*v_lower_pad_heads*/},
                         /*strict_elementwise=*/true);
}

TEST(cm_vlsdpa_gpu_test, mixed_input_runtime_pitches_v_padded) {
    run_mixed_pitch_case({2 /*H*/, 72 /*S*/, {0, 16} /*cu_seqlens*/,
                          0 /*q_lower_pad_heads*/, 0 /*k_lower_pad_heads*/, 4 /*v_lower_pad_heads*/});
}

TEST(cm_vlsdpa_gpu_test, mixed_input_runtime_pitches_control_contiguous) {
    run_mixed_pitch_case({2 /*H*/, 72 /*S*/, {0, 16} /*cu_seqlens*/,
                          0 /*q_lower_pad_heads*/, 0 /*k_lower_pad_heads*/, 0 /*v_lower_pad_heads*/});
}

TEST(cm_vlsdpa_gpu_test, mixed_input_runtime_pitches_q_padded) {
    run_mixed_pitch_case({2 /*H*/, 72 /*S*/, {0, 16} /*cu_seqlens*/,
                          4 /*q_lower_pad_heads*/, 0 /*k_lower_pad_heads*/, 0 /*v_lower_pad_heads*/});
}

TEST(cm_vlsdpa_gpu_test, mixed_input_runtime_pitches_k_padded) {
    run_mixed_pitch_case({2 /*H*/, 72 /*S*/, {0, 16} /*cu_seqlens*/,
                          0 /*q_lower_pad_heads*/, 4 /*k_lower_pad_heads*/, 0 /*v_lower_pad_heads*/});
}

TEST(cm_vlsdpa_gpu_test, mixed_input_runtime_pitches_qkv_all_padded) {
    // Distinct lower pads per input enforce different base offsets for all three streams.
    run_mixed_pitch_case({2 /*H*/, 72 /*S*/, {0, 16} /*cu_seqlens*/,
                          2 /*q_lower_pad_heads*/, 4 /*k_lower_pad_heads*/, 6 /*v_lower_pad_heads*/}, true);
}

TEST(cm_vlsdpa_gpu_test, mixed_input_runtime_pitches_qk_equal_v_diff_dynamic_l) {
    run_mixed_pitch_case({2 /*H*/, 72 /*S*/, {0, 16} /*cu_seqlens*/,
                          0 /*q_lower_pad_heads*/, 0 /*k_lower_pad_heads*/, 4 /*v_lower_pad_heads*/});
    run_mixed_pitch_case({2 /*H*/, 72 /*S*/, {0, 16, 32} /*cu_seqlens*/,
                          0 /*q_lower_pad_heads*/, 0 /*k_lower_pad_heads*/, 4 /*v_lower_pad_heads*/});
}

TEST(cm_vlsdpa_gpu_test, mixed_input_runtime_pitches_headsize_param) {
    const std::vector<mixed_pitch_case_params> cases = {
        {1, 64,  {0, 16}, 0, 0, 2},
        {1, 72,  {0, 16}, 0, 0, 2},
        {2, 64,  {0, 16}, 0, 0, 4},
        {2, 72,  {0, 16}, 0, 0, 4},
        {2, 128, {0, 16}, 0, 0, 4},
    };

    for (const auto& test_case : cases) {
        run_mixed_pitch_case(test_case);
    }
}

class scoped_env_var {
public:
    explicit scoped_env_var(std::string name) : m_name(std::move(name)) {
        if (const char* prev = std::getenv(m_name.c_str())) {
            m_had_prev = true;
            m_prev = prev;
        }
        unset();
    }

    ~scoped_env_var() {
        if (m_had_prev) {
            set(m_prev);
        } else {
            unset();
        }
    }

    scoped_env_var(const scoped_env_var&) = delete;
    scoped_env_var& operator=(const scoped_env_var&) = delete;

    void set(const std::string& value) {
#ifdef _WIN32
        _putenv_s(m_name.c_str(), value.c_str());
#else
        ::setenv(m_name.c_str(), value.c_str(), 1);
#endif
    }

    void unset() {
#ifdef _WIN32
        _putenv_s(m_name.c_str(), "");
#else
        ::unsetenv(m_name.c_str());
#endif
    }

private:
    std::string m_name;
    std::string m_prev;
    bool m_had_prev = false;
};

// ---------------------------------------------------------------------------------------------------------------------
// OpenCL vl_sdpa on the sdpa_ocl lane (CVS-201856).
// Each case disables CM, so a pass cannot come from the CM kernel, checks the dispatched implementation, and compares
// against a host reference computed in double from the same rounded inputs rather than against another GPU kernel.
// ---------------------------------------------------------------------------------------------------------------------

bool ocl_vlsdpa_lane_available() {
    return cldnn::paged_attention::sdpa_ocl_selected(get_test_engine().get_device_info());
}

struct ocl_vlsdpa_params {
    data_types dt;
    int32_t num_heads;
    int32_t head_size;
    std::vector<int32_t> cu_seqlens;
};

std::string ocl_vlsdpa_param_name(const testing::TestParamInfo<ocl_vlsdpa_params>& info) {
    const auto& p = info.param;
    std::string name = ov::element::Type(p.dt).get_type_name() + "_h" + std::to_string(p.num_heads) + "_s" + std::to_string(p.head_size) + "_cu";
    for (const auto v : p.cu_seqlens) {
        name += "_" + std::to_string(v);
    }
    return name;
}

// Values from [-1, 1] rounded to the type of mem; returns what was stored.
std::vector<float> fill_rounded(cldnn::memory::ptr mem, tests::random_generator& rg) {
    const auto& l = mem->get_layout();
    const auto src = rg.generate_random_1d<float>(ov::shape_size(l.get_shape()), -1.0f, 1.0f);
    if (l.data_type == data_types::bf16) {
        std::vector<ov::bfloat16> typed(src.begin(), src.end());
        set_values(mem, typed);
        return std::vector<float>(typed.begin(), typed.end());
    }
    OPENVINO_ASSERT(l.data_type == data_types::f16, "fill_rounded: unexpected data type ", l.data_type);
    std::vector<ov::float16> typed(src.begin(), src.end());
    set_values(mem, typed);
    return std::vector<float>(typed.begin(), typed.end());
}

// out[t, h, :] = softmax_j(q[t, h] . k[j, h] / sqrt(S)) v[j, h] over the keys j of the subsequence holding token t.
// Q, K, V and the output are [L, H, S].
std::vector<double> vlsdpa_reference(const std::vector<float>& q,
                                     const std::vector<float>& k,
                                     const std::vector<float>& v,
                                     int32_t num_heads,
                                     int32_t head_size,
                                     const std::vector<int32_t>& cu_seqlens) {
    const auto H = static_cast<size_t>(num_heads);
    const auto S = static_cast<size_t>(head_size);
    const auto L = static_cast<size_t>(cu_seqlens.back());
    std::vector<double> out(L * H * S, 0.0);
    const double scale = 1.0 / std::sqrt(static_cast<double>(S));
    std::vector<double> logit;
    std::vector<double> acc(S);
    for (size_t seg = 1; seg < cu_seqlens.size(); ++seg) {
        const auto begin = static_cast<size_t>(cu_seqlens[seg - 1]);
        const auto end = static_cast<size_t>(cu_seqlens[seg]);
        logit.assign(end - begin, 0.0);
        for (size_t t = begin; t < end; ++t) {
            for (size_t h = 0; h < H; ++h) {
                const float* q_row = q.data() + (t * H + h) * S;
                double max_logit = -std::numeric_limits<double>::infinity();
                for (size_t j = begin; j < end; ++j) {
                    const float* k_row = k.data() + (j * H + h) * S;
                    double dot = 0.0;
                    for (size_t c = 0; c < S; ++c) {
                        dot += static_cast<double>(q_row[c]) * static_cast<double>(k_row[c]);
                    }
                    logit[j - begin] = dot * scale;
                    max_logit = std::max(max_logit, logit[j - begin]);
                }
                std::fill(acc.begin(), acc.end(), 0.0);
                double sum = 0.0;
                for (size_t j = begin; j < end; ++j) {
                    const double w = std::exp(logit[j - begin] - max_logit);
                    sum += w;
                    const float* v_row = v.data() + (j * H + h) * S;
                    for (size_t c = 0; c < S; ++c) {
                        acc[c] += w * static_cast<double>(v_row[c]);
                    }
                }
                for (size_t c = 0; c < S; ++c) {
                    out[(t * H + h) * S + c] = acc[c] / sum;
                }
            }
        }
    }
    return out;
}

void expect_matches_reference(cldnn::memory::ptr output,
                              const std::vector<double>& ref,
                              data_types dt,
                              int32_t num_heads,
                              int32_t head_size,
                              const std::string& what) {
    cldnn::mem_lock<float, mem_lock_type::read> got(output, get_test_stream());
    ASSERT_EQ(got.size(), ref.size()) << what;
    const double tol = dt == data_types::bf16 ? 2e-2 : 5e-3;
    double max_abs_err = 0.0;
    size_t max_idx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i])) << what << ": non-finite output at index " << i;
        const double err = std::abs(static_cast<double>(got[i]) - ref[i]);
        if (err > max_abs_err) {
            max_abs_err = err;
            max_idx = i;
        }
    }
    const size_t token_size = static_cast<size_t>(num_heads) * static_cast<size_t>(head_size);
    ASSERT_LE(max_abs_err, tol) << what << ": max abs error at index " << max_idx << " (token " << max_idx / token_size << ", head "
                                << (max_idx % token_size) / static_cast<size_t>(head_size) << ")";
}

void expect_ocl_vlsdpa_dispatch(cldnn::network& net) {
    expect_vlsdpa_impl_type(net, impl_types::ocl);
    auto inst = net.get_primitive("vlsdpa");
    const auto entries = inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries();
    EXPECT_NE(entries.find("sdpa_ocl"), std::string::npos) << "dispatched: " << entries;
}

ExecutionConfig ocl_vlsdpa_config(bool use_cm = false) {
    ExecutionConfig config = get_test_default_config(get_test_engine());
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::use_cm(use_cm));
    return config;
}

// vl_sdpa over [L, H, S] inputs q_in / k_in / v_in and cu_seqlens "cu"; "result" is the f32 output, [L, H, S].
// A non-zero lower_pad_heads[i] routes input i through a reorder to a feature-padded layout of static_len tokens, so
// each input gets its own base offset and token pitch.
topology make_ocl_vlsdpa_topology(data_types dt,
                                  int32_t num_heads,
                                  int32_t head_size,
                                  const std::array<int32_t, 3>& lower_pad_heads = {0, 0, 0},
                                  int32_t static_len = -1) {
    const std::vector<int64_t> order = {1, 0, 2};
    topology topo;
    topo.add(input_layout("q_in", layout({-1, num_heads, head_size}, dt, format::bfyx)));
    topo.add(input_layout("k_in", layout({-1, num_heads, head_size}, dt, format::bfyx)));
    topo.add(input_layout("v_in", layout({-1, num_heads, head_size}, dt, format::bfyx)));
    topo.add(input_layout("cu", layout({-1}, data_types::i32, format::bfyx)));

    std::vector<input_info> inputs;
    const std::array<std::string, 3> names = {"q", "k", "v"};
    for (size_t i = 0; i < names.size(); ++i) {
        const std::string in_name = names[i] + "_in";
        if (lower_pad_heads[i] == 0) {
            inputs.emplace_back(in_name);
            continue;
        }
        OPENVINO_ASSERT(static_len > 0, "a padded input needs a static length");
        const std::string padded_name = names[i] + "_padded";
        topo.add(reorder(padded_name,
                         input_info(in_name),
                         layout({static_len, num_heads, head_size}, dt, format::bfyx, padding({0, lower_pad_heads[i], 0, 0}, {0, 0, 0, 0}))));
        inputs.emplace_back(padded_name);
    }
    inputs.emplace_back("cu");

    topo.add(vl_sdpa("vlsdpa", inputs, order, order, order, order));
    topo.add(reorder("result", input_info("vlsdpa"), format::bfyx, data_types::f32));
    return topo;
}

struct ocl_vlsdpa_inputs {
    cldnn::memory::ptr q, k, v, cu;
    std::vector<float> q_host, k_host, v_host;
};

ocl_vlsdpa_inputs make_ocl_vlsdpa_inputs(data_types dt,
                                         int32_t num_heads,
                                         int32_t head_size,
                                         const std::vector<int32_t>& cu_seqlens,
                                         tests::random_generator& rg) {
    auto& engine = get_test_engine();
    const int32_t L = cu_seqlens.back();
    ocl_vlsdpa_inputs in;
    in.q = engine.allocate_memory(layout({L, num_heads, head_size}, dt, format::bfyx));
    in.k = engine.allocate_memory(layout({L, num_heads, head_size}, dt, format::bfyx));
    in.v = engine.allocate_memory(layout({L, num_heads, head_size}, dt, format::bfyx));
    in.cu = engine.allocate_memory(layout({static_cast<ov::Dimension::value_type>(cu_seqlens.size())}, data_types::i32, format::bfyx));
    in.q_host = fill_rounded(in.q, rg);
    in.k_host = fill_rounded(in.k, rg);
    in.v_host = fill_rounded(in.v, rg);
    set_values(in.cu, cu_seqlens);
    return in;
}

cldnn::memory::ptr execute_ocl_vlsdpa(cldnn::network& net, const ocl_vlsdpa_inputs& in) {
    net.set_input_data("q_in", in.q);
    net.set_input_data("k_in", in.k);
    net.set_input_data("v_in", in.v);
    net.set_input_data("cu", in.cu);
    return net.execute().at("result").get_memory();
}

void run_ocl_vlsdpa_case(const ocl_vlsdpa_params& p, bool is_caching_test, const std::array<int32_t, 3>& lower_pad_heads = {0, 0, 0}) {
    ASSERT_EQ(p.cu_seqlens.front(), 0);
    auto& engine = get_test_engine();
    tests::random_generator rg("ocl_vlsdpa_" + ocl_vlsdpa_param_name({p, 0}));

    auto topo = make_ocl_vlsdpa_topology(p.dt, p.num_heads, p.head_size, lower_pad_heads, p.cu_seqlens.back());
    auto net = get_network(engine, topo, ocl_vlsdpa_config(), get_test_stream_ptr(), is_caching_test);

    const auto in = make_ocl_vlsdpa_inputs(p.dt, p.num_heads, p.head_size, p.cu_seqlens, rg);
    auto output = execute_ocl_vlsdpa(*net, in);
    expect_ocl_vlsdpa_dispatch(*net);

    const std::array<std::string, 3> padded_names = {"q_padded", "k_padded", "v_padded"};
    for (size_t i = 0; i < padded_names.size(); ++i) {
        if (lower_pad_heads[i] == 0) {
            continue;
        }
        const auto runtime_layout = net->get_primitive(padded_names[i])->get_output_layout();
        ASSERT_EQ(static_cast<int32_t>(runtime_layout.get_linear_offset()), lower_pad_heads[i] * p.head_size) << padded_names[i];
        ASSERT_EQ(static_cast<int32_t>(runtime_layout.get_pitches()[0]), (lower_pad_heads[i] + p.num_heads) * p.head_size) << padded_names[i];
    }

    const auto ref = vlsdpa_reference(in.q_host, in.k_host, in.v_host, p.num_heads, p.head_size, p.cu_seqlens);
    expect_matches_reference(output, ref, p.dt, p.num_heads, p.head_size, ocl_vlsdpa_param_name({p, 0}));
}

class ocl_vlsdpa_gpu_test : public ::testing::TestWithParam<ocl_vlsdpa_params> {};

TEST_P(ocl_vlsdpa_gpu_test, matches_host_reference_without_cm) {
    if (!ocl_vlsdpa_lane_available())
        GTEST_SKIP() << "no sdpa_ocl lane on this device";
    scoped_env_var env_guard("OV_GPU_USE_CM");
    run_ocl_vlsdpa_case(GetParam(), /*is_caching_test=*/false);
}

std::vector<ocl_vlsdpa_params> ocl_vlsdpa_cases() {
    // Vision attention heads: Qwen3-VL-4B (16 x 64), Qwen3-VL-8B (16 x 72), Qwen2.5-VL (16 x 80), and a wide head.
    const std::vector<std::pair<int32_t, int32_t>> heads = {{16, 64}, {16, 72}, {16, 80}, {2, 128}};
    const std::vector<std::vector<int32_t>> cu_seqlens = {
        {0, 3, 14, 31},                                // unaligned adjacent subsequences
        {0, 15, 31, 48, 79, 111, 144, 207, 271, 336},  // 15/16/17, 31/32/33 and 63/64/65 tokens: tile boundaries
        {0, 1, 2, 40},                                 // single-token subsequences
        {0, 300},                                      // one subsequence over several query and key tiles
    };
    std::vector<ocl_vlsdpa_params> cases;
    for (const auto dt : {data_types::bf16, data_types::f16}) {
        for (const auto& [num_heads, head_size] : heads) {
            for (const auto& cu : cu_seqlens) {
                cases.push_back({dt, num_heads, head_size, cu});
            }
        }
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(smoke_ocl_vlsdpa_gpu_test, ocl_vlsdpa_gpu_test, ::testing::ValuesIn(ocl_vlsdpa_cases()), ocl_vlsdpa_param_name);

TEST(smoke_ocl_vlsdpa_gpu_test, small_window_dispatch_boundary) {
    if (!ocl_vlsdpa_lane_available())
        GTEST_SKIP() << "no sdpa_ocl lane on this device";
    scoped_env_var env_guard("OV_GPU_USE_CM");
    run_ocl_vlsdpa_case({data_types::f16, 16, 80, {0, 128}}, /*is_caching_test=*/false);
    run_ocl_vlsdpa_case({data_types::f16, 16, 80, {0, 129}}, /*is_caching_test=*/false);
}

TEST(smoke_ocl_vlsdpa_gpu_test, caching) {
    if (!ocl_vlsdpa_lane_available())
        GTEST_SKIP() << "no sdpa_ocl lane on this device";
    scoped_env_var env_guard("OV_GPU_USE_CM");
    run_ocl_vlsdpa_case({data_types::bf16, 16, 64, {0, 3, 14, 31}}, /*is_caching_test=*/true);
    run_ocl_vlsdpa_case({data_types::f16, 16, 80, {0, 15, 31, 48}}, /*is_caching_test=*/true);
}

TEST(smoke_ocl_vlsdpa_gpu_test, per_input_offsets_and_pitches) {
    if (!ocl_vlsdpa_lane_available())
        GTEST_SKIP() << "no sdpa_ocl lane on this device";
    scoped_env_var env_guard("OV_GPU_USE_CM");
    for (const auto dt : {data_types::bf16, data_types::f16}) {
        run_ocl_vlsdpa_case({dt, 2, 72, {0, 3, 14, 31}}, /*is_caching_test=*/false, {2, 4, 6});
        run_ocl_vlsdpa_case({dt, 2, 64, {0, 16, 33}}, /*is_caching_test=*/false, {0, 0, 4});
    }
}

// Changing the keys and values of one subsequence must not change any output token of the other subsequences.
TEST(smoke_ocl_vlsdpa_gpu_test, subsequences_are_isolated) {
    if (!ocl_vlsdpa_lane_available())
        GTEST_SKIP() << "no sdpa_ocl lane on this device";
    scoped_env_var env_guard("OV_GPU_USE_CM");

    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    const ocl_vlsdpa_params p{data_types::bf16, 2, 64, {0, 17, 40, 57}};
    const int32_t begin = p.cu_seqlens[1];
    const int32_t end = p.cu_seqlens[2];
    const size_t token_size = static_cast<size_t>(p.num_heads) * static_cast<size_t>(p.head_size);

    auto topo = make_ocl_vlsdpa_topology(p.dt, p.num_heads, p.head_size);
    auto net = get_network(engine, topo, ocl_vlsdpa_config(), get_test_stream_ptr(), false);

    auto in = make_ocl_vlsdpa_inputs(p.dt, p.num_heads, p.head_size, p.cu_seqlens, rg);
    std::vector<float> before;
    {
        auto output = execute_ocl_vlsdpa(*net, in);
        cldnn::mem_lock<float, mem_lock_type::read> data(output, get_test_stream());
        before.assign(data.begin(), data.end());
    }

    // Replace K and V of the middle subsequence.
    for (auto* host : {&in.k_host, &in.v_host}) {
        const auto fresh = rg.generate_random_1d<float>(static_cast<size_t>(end - begin) * token_size, -1.0f, 1.0f);
        std::copy(fresh.begin(), fresh.end(), host->begin() + static_cast<ptrdiff_t>(begin * token_size));
    }
    std::vector<ov::bfloat16> k_typed(in.k_host.begin(), in.k_host.end());
    std::vector<ov::bfloat16> v_typed(in.v_host.begin(), in.v_host.end());
    set_values(in.k, k_typed);
    set_values(in.v, v_typed);
    in.k_host.assign(k_typed.begin(), k_typed.end());
    in.v_host.assign(v_typed.begin(), v_typed.end());

    auto output = execute_ocl_vlsdpa(*net, in);
    expect_ocl_vlsdpa_dispatch(*net);
    {
        cldnn::mem_lock<float, mem_lock_type::read> after(output, get_test_stream());
        ASSERT_EQ(after.size(), before.size());
        bool changed = false;
        for (size_t i = 0; i < before.size(); ++i) {
            const auto token = static_cast<int32_t>(i / token_size);
            if (token >= begin && token < end) {
                changed |= after[i] != before[i];
            } else {
                ASSERT_EQ(after[i], before[i]) << "token " << token << " outside the modified subsequence changed";
            }
        }
        EXPECT_TRUE(changed) << "the modified subsequence did not change";
    }
    const auto ref = vlsdpa_reference(in.q_host, in.k_host, in.v_host, p.num_heads, p.head_size, p.cu_seqlens);
    expect_matches_reference(output, ref, p.dt, p.num_heads, p.head_size, "after modifying the middle subsequence");
}

// One dynamic network reused over runtime cu_seqlens: the same total length split differently, and other lengths.
TEST(smoke_ocl_vlsdpa_gpu_test, dynamic_cu_seqlens_reuse_network) {
    if (!ocl_vlsdpa_lane_available())
        GTEST_SKIP() << "no sdpa_ocl lane on this device";
    scoped_env_var env_guard("OV_GPU_USE_CM");

    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    for (const auto dt : {data_types::bf16, data_types::f16}) {
        const int32_t num_heads = 16;
        const int32_t head_size = 64;
        auto topo = make_ocl_vlsdpa_topology(dt, num_heads, head_size);
        auto net = get_network(engine, topo, ocl_vlsdpa_config(), get_test_stream_ptr(), false);

        const std::vector<std::vector<int32_t>> steps = {{0, 48}, {0, 17, 48}, {0, 1, 47, 48}, {0, 5, 6, 100}, {0, 48}};
        for (size_t step = 0; step < steps.size(); ++step) {
            const auto in = make_ocl_vlsdpa_inputs(dt, num_heads, head_size, steps[step], rg);
            auto output = execute_ocl_vlsdpa(*net, in);
            expect_ocl_vlsdpa_dispatch(*net);
            const auto ref = vlsdpa_reference(in.q_host, in.k_host, in.v_host, num_heads, head_size, steps[step]);
            expect_matches_reference(output, ref, dt, num_heads, head_size, ov::element::Type(dt).get_type_name() + " step " + std::to_string(step));
        }
    }
}

TEST(smoke_ocl_vlsdpa_gpu_test, same_shape_cu_seqlens_updates_dispatch) {
    if (!ocl_vlsdpa_lane_available())
        GTEST_SKIP() << "no sdpa_ocl lane on this device";
    scoped_env_var env_guard("OV_GPU_USE_CM");

    constexpr int32_t num_heads = 16;
    constexpr int32_t head_size = 64;
    constexpr auto dt = data_types::f16;
    const std::vector<std::vector<int32_t>> steps = {{0, 64, 128}, {0, 65, 128}};
    tests::random_generator rg(GET_SUITE_NAME);
    auto topo = make_ocl_vlsdpa_topology(dt, num_heads, head_size);
    auto net = get_network(get_test_engine(), topo, ocl_vlsdpa_config(), get_test_stream_ptr(), false);
    const auto in = make_ocl_vlsdpa_inputs(dt, num_heads, head_size, steps.front(), rg);
    for (const auto& offsets : steps) {
        SCOPED_TRACE(offsets[1]);
        set_values(in.cu, offsets);
        auto output = execute_ocl_vlsdpa(*net, in);
        expect_ocl_vlsdpa_dispatch(*net);
        const auto ref = vlsdpa_reference(in.q_host, in.k_host, in.v_host, num_heads, head_size, offsets);
        expect_matches_reference(output, ref, dt, num_heads, head_size, "same-shape cu_seqlens update");
    }
}

// cu_seqlens without a start/end pair is rejected before the dispatch walks its subsequences.
TEST(smoke_ocl_vlsdpa_gpu_test, rejects_cu_seqlens_without_subsequence) {
    if (!ocl_vlsdpa_lane_available())
        GTEST_SKIP() << "no sdpa_ocl lane on this device";
    scoped_env_var env_guard("OV_GPU_USE_CM");

    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    const int32_t num_heads = 2;
    const int32_t head_size = 64;
    auto topo = make_ocl_vlsdpa_topology(data_types::f16, num_heads, head_size);
    auto net = get_network(engine, topo, ocl_vlsdpa_config(), get_test_stream_ptr(), false);

    for (const auto& cu_seqlens : std::vector<std::vector<int32_t>>{{}, {16}}) {
        auto in = make_ocl_vlsdpa_inputs(data_types::f16, num_heads, head_size, {0, 16}, rg);
        if (cu_seqlens.empty()) {
            in.cu = engine.allocate_memory(layout({0}, data_types::i32, format::bfyx));
        } else {
            in.cu = engine.allocate_memory(layout({1}, data_types::i32, format::bfyx));
            set_values(in.cu, cu_seqlens);
        }
        EXPECT_ANY_THROW(execute_ocl_vlsdpa(*net, in)) << cu_seqlens.size() << " cu_seqlens elements";
    }
}

// Q, K and V as in-place Split views of one fused [L, 3 * H, S] tensor, the layout of the Qwen-VL vision QKV projection.
TEST(smoke_ocl_vlsdpa_gpu_test, fused_qkv_views) {
    if (!ocl_vlsdpa_lane_available())
        GTEST_SKIP() << "no sdpa_ocl lane on this device";
    scoped_env_var env_guard("OV_GPU_USE_CM");

    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    for (const auto dt : {data_types::bf16, data_types::f16}) {
        const int32_t H = 4;
        const int32_t S = 80;
        const std::vector<int32_t> cu_seqlens = {0, 3, 14, 31, 64};
        const int32_t L = cu_seqlens.back();
        const std::vector<int64_t> order = {1, 0, 2};

        auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
        set_values<int64_t>(axis_mem, {1});

        topology topo;
        topo.add(input_layout("fused", layout({-1, 3 * H, S}, dt, format::bfyx)));
        topo.add(input_layout("cu", layout({-1}, data_types::i32, format::bfyx)));
        topo.add(data("split_axis", axis_mem));
        const auto slice_shape = tensor(batch(1), feature(H), spatial(S, 1));
        const std::array<std::string, 3> names = {"q", "k", "v"};
        for (int32_t i = 0; i < 3; ++i) {
            topo.add(crop(names[i],
                          {input_info("fused"), input_info("split_axis")},
                          slice_shape,
                          tensor(feature(i * H)),
                          crop_ngraph_op_mode::split,
                          i,
                          /*axis*/ 1,
                          /*num_splits*/ 3));
        }
        topo.add(vl_sdpa("vlsdpa", {input_info("q"), input_info("k"), input_info("v"), input_info("cu")}, order, order, order, order));
        topo.add(reorder("result", input_info("vlsdpa"), format::bfyx, data_types::f32));

        auto config = ocl_vlsdpa_config();
        config.set_property(ov::intel_gpu::optimize_data(true));
        auto net = get_network(engine, topo, config, get_test_stream_ptr(), false);

        auto fused_mem = engine.allocate_memory(layout({L, 3 * H, S}, dt, format::bfyx));
        auto cu_mem = engine.allocate_memory(layout({static_cast<ov::Dimension::value_type>(cu_seqlens.size())}, data_types::i32, format::bfyx));
        const auto fused_host = fill_rounded(fused_mem, rg);
        set_values(cu_mem, cu_seqlens);

        net->set_input_data("fused", fused_mem);
        net->set_input_data("cu", cu_mem);
        auto output = net->execute().at("result").get_memory();
        expect_ocl_vlsdpa_dispatch(*net);

        // The crops stay views of the fused buffer: no copy, an offset per input and the fused row pitch.
        for (int32_t i = 0; i < 3; ++i) {
            auto crop_inst = net->get_primitive(names[i]);
            EXPECT_TRUE(crop_inst->can_be_optimized()) << names[i];
            const auto runtime_layout = crop_inst->get_output_layout();
            EXPECT_EQ(static_cast<int32_t>(runtime_layout.get_linear_offset()), i * H * S) << names[i];
            EXPECT_EQ(static_cast<int32_t>(runtime_layout.get_pitches()[0]), 3 * H * S) << names[i];
        }

        std::array<std::vector<float>, 3> qkv;
        for (int32_t i = 0; i < 3; ++i) {
            qkv[i].reserve(static_cast<size_t>(L) * H * S);
            for (int32_t t = 0; t < L; ++t) {
                const auto row = fused_host.begin() + (static_cast<ptrdiff_t>(t) * 3 * H + i * H) * S;
                qkv[i].insert(qkv[i].end(), row, row + static_cast<ptrdiff_t>(H) * S);
            }
        }
        const auto ref = vlsdpa_reference(qkv[0], qkv[1], qkv[2], H, S, cu_seqlens);
        expect_matches_reference(output, ref, dt, H, S, ov::element::Type(dt).get_type_name());
    }
}

// The OpenCL implementation serves both precisions with CM enabled, so CM is used only where OpenCL does not apply.
TEST(smoke_ocl_vlsdpa_gpu_test, preferred_over_cm) {
    if (!ocl_vlsdpa_lane_available())
        GTEST_SKIP() << "no sdpa_ocl lane on this device";
    scoped_env_var env_guard("OV_GPU_USE_CM");

    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    for (const auto dt : {data_types::bf16, data_types::f16}) {
        const std::vector<int32_t> cu_seqlens = {0, 3, 14, 31};
        auto topo = make_ocl_vlsdpa_topology(dt, 16, 64);
        auto net = get_network(engine, topo, ocl_vlsdpa_config(/*use_cm=*/true), get_test_stream_ptr(), false);
        const auto in = make_ocl_vlsdpa_inputs(dt, 16, 64, cu_seqlens, rg);
        auto output = execute_ocl_vlsdpa(*net, in);
        expect_ocl_vlsdpa_dispatch(*net);
        const auto ref = vlsdpa_reference(in.q_host, in.k_host, in.v_host, 16, 64, cu_seqlens);
        expect_matches_reference(output, ref, dt, 16, 64, ov::element::Type(dt).get_type_name());
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// SDPAToVLSDPA gating in the GPU pipeline. The rewrite replaces the attention_mask input with cu_seq_lens, after which a
// mask SDPA can no longer be built, so it must happen only when a vl_sdpa implementation will serve every rewritten op.
// ---------------------------------------------------------------------------------------------------------------------

static std::shared_ptr<ov::Model> build_qwenvl_sdpa_model(int64_t num_heads = 8, int64_t head_size = 64, bool with_transposes = true) {
    const auto qkv_shape = with_transposes ? ov::PartialShape{-1, num_heads, head_size} : ov::PartialShape{num_heads, -1, head_size};
    auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, qkv_shape);
    auto k = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, qkv_shape);
    auto v = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, qkv_shape);
    auto mask = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, -1});
    mask->set_friendly_name("attention_mask");
    mask->get_output_tensor(0).set_names({"attention_mask"});

    if (!with_transposes) {
        // SDPAToVLSDPA keeps VLSDPA's orders empty without the {1, 0, 2} Transposes to fuse.
        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, mask, false);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{q, k, v, mask});
        model->set_rt_info("QWenVL", "model_type_hint");
        return model;
    }

    auto order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {1, 0, 2});
    auto transpose_q = std::make_shared<ov::op::v1::Transpose>(q, order);
    auto transpose_k = std::make_shared<ov::op::v1::Transpose>(k, order);
    auto transpose_v = std::make_shared<ov::op::v1::Transpose>(v, order);

    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(transpose_q, transpose_k, transpose_v, mask, false);
    auto transpose_o = std::make_shared<ov::op::v1::Transpose>(sdpa, order);

    auto model = std::make_shared<ov::Model>(ov::OutputVector{transpose_o}, ov::ParameterVector{q, k, v, mask});
    model->set_rt_info("QWenVL", "model_type_hint");
    return model;
}

static bool has_vlsdpa(const std::shared_ptr<const ov::Model>& model) {
    const auto ops = model->get_ordered_ops();
    return std::any_of(ops.begin(), ops.end(), [](const auto& op) {
        return ov::is_type<ov::op::internal::VLSDPA>(op);
    });
}

struct vlsdpa_pipeline_case {
    ov::element::Type inference_precision;
    std::optional<bool> use_cm;
    int64_t head_size = 64;
    bool with_transposes = true;
};

// Runs the GPU transformations; returns whether SDPA became VLSDPA and checks the matching input name.
static bool apply_gpu_pipeline(const vlsdpa_pipeline_case& c) {
    auto& engine = get_test_engine();
    auto context = std::make_shared<ov::intel_gpu::RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto model = build_qwenvl_sdpa_model(8, c.head_size, c.with_transposes);
    auto config = get_test_default_config(engine);
    config.set_user_property(ov::hint::inference_precision(c.inference_precision));
    if (c.use_cm) {
        config.set_property(ov::intel_gpu::use_cm(*c.use_cm));
    }
    config.finalize(context.get(), model.get());

    ov::intel_gpu::TransformationsPipeline pipeline(config, context);
    pipeline.apply(model);

    const bool converted = has_vlsdpa(model);
    EXPECT_EQ(model->inputs().size(), 4U);
    if (model->inputs().size() == 4U) {
        EXPECT_GT(model->input(3).get_names().count(converted ? "cu_seq_lens" : "attention_mask"), 0U);
    }
    return converted;
}

// Disabling CM, by property or by OV_GPU_USE_CM, no longer disables VLSDPA where the OpenCL implementation serves it.
TEST(vlsdpa_transformation, cm_disabled_by_property_or_env_keeps_ocl_vlsdpa) {
    // Isolate OV_GPU_USE_CM because PluginConfig::finalize() applies env vars after set_property().
    scoped_env_var env_guard("OV_GPU_USE_CM");
    const bool ocl = ocl_vlsdpa_lane_available();

    for (const auto precision : {ov::element::f16, ov::element::bf16}) {
        EXPECT_EQ(apply_gpu_pipeline({precision, false}), ocl) << precision;

        env_guard.set("0");
        EXPECT_EQ(apply_gpu_pipeline({precision, std::nullopt}), ocl) << precision << " with OV_GPU_USE_CM=0";
        env_guard.unset();
    }
}

TEST(vlsdpa_transformation, bf16_converted_without_cm) {
    if (!ocl_vlsdpa_lane_available())
        GTEST_SKIP() << "no sdpa_ocl lane on this device";
    scoped_env_var env_guard("OV_GPU_USE_CM");
    for (const int64_t head_size : {64, 72, 80, 128}) {
        EXPECT_TRUE(apply_gpu_pipeline({ov::element::bf16, false, head_size})) << "head size " << head_size;
    }
}

// Neither backend serves f32, and no OpenCL tiling exists past 512: the mask SDPA must stay.
TEST(vlsdpa_transformation, sdpa_kept_when_no_backend_supports_it) {
    scoped_env_var env_guard("OV_GPU_USE_CM");
    EXPECT_FALSE(apply_gpu_pipeline({ov::element::f32, false}));
    EXPECT_FALSE(apply_gpu_pipeline({ov::element::f32, true}));
    EXPECT_FALSE(apply_gpu_pipeline({ov::element::bf16, false, 576}));
    EXPECT_FALSE(apply_gpu_pipeline({ov::element::f16, false, 576}));
}

// Without the {1, 0, 2} Transposes the VLSDPA would keep empty orders, which sdpa_ocl does not serve: without CM the
// mask SDPA must stay.
TEST(vlsdpa_transformation, sdpa_kept_without_fusable_transposes_and_cm) {
    scoped_env_var env_guard("OV_GPU_USE_CM");
    for (const auto precision : {ov::element::f16, ov::element::bf16}) {
        EXPECT_FALSE(apply_gpu_pipeline({precision, false, 64, /*with_transposes=*/false})) << precision;
    }
}

TEST(cm_vlsdpa_gpu_test, sdpa_converted_to_vlsdpa_when_enabled) {
    if (!cm_vlsdpa_gpu_test::check_vlsdpa_available())
        GTEST_SKIP();

    scoped_env_var env_guard("OV_GPU_USE_CM");
    EXPECT_TRUE(apply_gpu_pipeline({ov::element::f16, true}));
}

} // namespace
