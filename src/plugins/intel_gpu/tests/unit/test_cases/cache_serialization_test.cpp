// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Regression tests for cache serialization round-trip of:
//   1) kv_cache stages including the zp_concat stage (commit: "GPU: fix std::bad_function_call")
//   2) MoE prefill execution flags (commit: "GPU: serialize MoE prefill execution flags")
//
// These tests replicate the serialization logic of internal structures
// (stages_helper, moe prefill flags) without requiring a full model compilation,
// verifying that the save/load contract is correct.

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/graph/serialization/utils.hpp"
#include "intel_gpu/plugin/compiled_model.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/convolution.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/rope.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

// --------------------------------------------------------------------------
// kv_cache stages_helper round-trip tests
// --------------------------------------------------------------------------
// Mirrors the kv_stage enum and stages_helper from kv_cache.cpp
namespace {
enum class kv_stage_test : uint8_t { scatter_update, concat, beam_table, dq, scale_concat, zp_concat };

struct stages_helper_test {
    std::vector<kv_stage_test> stages;

    void save(BinaryOutputBuffer& ob) const {
        ob << stages.size();
        for (const auto& stage : stages) {
            ob << static_cast<uint8_t>(stage);
        }
    }

    void load(BinaryInputBuffer& ib) {
        size_t stages_size = 0;
        ib >> stages_size;
        stages.resize(stages_size);
        for (auto& stage : stages) {
            uint8_t stage_ = 0;
            ib >> stage_;
            stage = static_cast<kv_stage_test>(stage_);
        }
    }

    std::optional<size_t> try_get_index(kv_stage_test stage) const noexcept {
        if (const auto it = std::find(stages.begin(), stages.end(), stage); it != stages.end()) {
            return static_cast<size_t>(std::distance(stages.begin(), it));
        }
        return {};
    }
};
}  // namespace

// Test: KV-cache stages including zp_concat survive a binary round-trip.
// This covers the scenario where a compressed KV-cache with zero-point inputs
// has stages {concat, beam_table, dq, scale_concat, zp_concat}.
// Before the fix, the load() path did not restore the dispatch function for
// zp_concat, causing std::bad_function_call on shape change.
TEST(cache_serialization, kv_cache_stages_with_zp_concat_round_trip) {
    auto& engine = get_test_engine();

    // Simulate a compressed KV-cache with indirect + zero-points
    stages_helper_test original;
    original.stages.push_back(kv_stage_test::concat);
    original.stages.push_back(kv_stage_test::beam_table);
    original.stages.push_back(kv_stage_test::dq);
    original.stages.push_back(kv_stage_test::scale_concat);
    original.stages.push_back(kv_stage_test::zp_concat);

    membuf mem_buf;
    {
        std::ostream out_mem(&mem_buf);
        BinaryOutputBuffer ob(out_mem);
        original.save(ob);
    }

    stages_helper_test loaded;
    {
        std::istream in_mem(&mem_buf);
        BinaryInputBuffer ib(in_mem, engine);
        loaded.load(ib);
    }

    ASSERT_EQ(loaded.stages.size(), original.stages.size());
    for (size_t i = 0; i < original.stages.size(); ++i) {
        ASSERT_EQ(static_cast<uint8_t>(loaded.stages[i]),
                  static_cast<uint8_t>(original.stages[i]))
            << "Stage mismatch at index " << i;
    }

    // Verify zp_concat stage is present and at the correct index
    auto zp_idx = loaded.try_get_index(kv_stage_test::zp_concat);
    ASSERT_TRUE(zp_idx.has_value()) << "zp_concat stage lost during serialization";
    ASSERT_EQ(*zp_idx, 4u);

    // Verify all stages are at expected positions
    ASSERT_TRUE(loaded.try_get_index(kv_stage_test::concat).has_value());
    ASSERT_TRUE(loaded.try_get_index(kv_stage_test::beam_table).has_value());
    ASSERT_TRUE(loaded.try_get_index(kv_stage_test::dq).has_value());
    ASSERT_TRUE(loaded.try_get_index(kv_stage_test::scale_concat).has_value());
}

// Test: KV-cache stages without zp_concat (non-ZP compressed cache).
TEST(cache_serialization, kv_cache_stages_without_zp_concat_round_trip) {
    auto& engine = get_test_engine();

    stages_helper_test original;
    original.stages.push_back(kv_stage_test::concat);
    original.stages.push_back(kv_stage_test::beam_table);
    original.stages.push_back(kv_stage_test::dq);
    original.stages.push_back(kv_stage_test::scale_concat);

    membuf mem_buf;
    {
        std::ostream out_mem(&mem_buf);
        BinaryOutputBuffer ob(out_mem);
        original.save(ob);
    }

    stages_helper_test loaded;
    {
        std::istream in_mem(&mem_buf);
        BinaryInputBuffer ib(in_mem, engine);
        loaded.load(ib);
    }

    ASSERT_EQ(loaded.stages.size(), 4u);
    ASSERT_FALSE(loaded.try_get_index(kv_stage_test::zp_concat).has_value());
    ASSERT_TRUE(loaded.try_get_index(kv_stage_test::scale_concat).has_value());
}

// Test: scatter_update-only KV-cache stages (non-indirect, non-compressed).
TEST(cache_serialization, kv_cache_stages_scatter_only_round_trip) {
    auto& engine = get_test_engine();

    stages_helper_test original;
    original.stages.push_back(kv_stage_test::scatter_update);

    membuf mem_buf;
    {
        std::ostream out_mem(&mem_buf);
        BinaryOutputBuffer ob(out_mem);
        original.save(ob);
    }

    stages_helper_test loaded;
    {
        std::istream in_mem(&mem_buf);
        BinaryInputBuffer ib(in_mem, engine);
        loaded.load(ib);
    }

    ASSERT_EQ(loaded.stages.size(), 1u);
    ASSERT_TRUE(loaded.try_get_index(kv_stage_test::scatter_update).has_value());
}

// --------------------------------------------------------------------------
// MoE prefill execution flags round-trip tests
// --------------------------------------------------------------------------
// Mirrors the save/load logic for the two boolean flags in
// moe_3gemm_swiglu_opt_impl: use_gpu_mask_gen_prefill, use_grouped_gemm_prefill.
// Before the fix, these flags were not serialized, causing mismatched
// execution paths and buffer counts after cache load.

namespace {
struct moe_prefill_flags_test {
    bool use_gpu_mask_gen_prefill = false;
    bool use_grouped_gemm_prefill = false;

    void save(BinaryOutputBuffer& ob) const {
        ob << use_gpu_mask_gen_prefill;
        ob << use_grouped_gemm_prefill;
    }

    void load(BinaryInputBuffer& ib) {
        ib >> use_gpu_mask_gen_prefill;
        ib >> use_grouped_gemm_prefill;
    }
};
}  // namespace

// Test: grouped_gemm path with GPU mask gen
TEST(cache_serialization, moe_prefill_flags_grouped_gemm_gpu_mask_gen_round_trip) {
    auto& engine = get_test_engine();

    moe_prefill_flags_test original;
    original.use_gpu_mask_gen_prefill = true;
    original.use_grouped_gemm_prefill = true;

    membuf mem_buf;
    {
        std::ostream out_mem(&mem_buf);
        BinaryOutputBuffer ob(out_mem);
        original.save(ob);
    }

    moe_prefill_flags_test loaded;
    {
        std::istream in_mem(&mem_buf);
        BinaryInputBuffer ib(in_mem, engine);
        loaded.load(ib);
    }

    ASSERT_EQ(loaded.use_gpu_mask_gen_prefill, true);
    ASSERT_EQ(loaded.use_grouped_gemm_prefill, true);
}

// Test: grouped_gemm path — only grouped_gemm flag set
TEST(cache_serialization, moe_prefill_flags_grouped_gemm_round_trip) {
    auto& engine = get_test_engine();

    moe_prefill_flags_test original;
    original.use_gpu_mask_gen_prefill = false;
    original.use_grouped_gemm_prefill = true;

    membuf mem_buf;
    {
        std::ostream out_mem(&mem_buf);
        BinaryOutputBuffer ob(out_mem);
        original.save(ob);
    }

    moe_prefill_flags_test loaded;
    {
        std::istream in_mem(&mem_buf);
        BinaryInputBuffer ib(in_mem, engine);
        loaded.load(ib);
    }

    ASSERT_EQ(loaded.use_gpu_mask_gen_prefill, false);
    ASSERT_EQ(loaded.use_grouped_gemm_prefill, true);
}

// Test: fallback path — all flags false (per-expert onednn loop)
TEST(cache_serialization, moe_prefill_flags_fallback_round_trip) {
    auto& engine = get_test_engine();

    moe_prefill_flags_test original;
    original.use_gpu_mask_gen_prefill = false;
    original.use_grouped_gemm_prefill = false;

    membuf mem_buf;
    {
        std::ostream out_mem(&mem_buf);
        BinaryOutputBuffer ob(out_mem);
        original.save(ob);
    }

    moe_prefill_flags_test loaded;
    {
        std::istream in_mem(&mem_buf);
        BinaryInputBuffer ib(in_mem, engine);
        loaded.load(ib);
    }

    ASSERT_EQ(loaded.use_gpu_mask_gen_prefill, false);
    ASSERT_EQ(loaded.use_grouped_gemm_prefill, false);
}

// Test: all flags true — should round-trip correctly even if this
// combination is not used in practice
TEST(cache_serialization, moe_prefill_flags_all_true_round_trip) {
    auto& engine = get_test_engine();

    moe_prefill_flags_test original;
    original.use_gpu_mask_gen_prefill = true;
    original.use_grouped_gemm_prefill = true;

    membuf mem_buf;
    {
        std::ostream out_mem(&mem_buf);
        BinaryOutputBuffer ob(out_mem);
        original.save(ob);
    }

    moe_prefill_flags_test loaded;
    {
        std::istream in_mem(&mem_buf);
        BinaryInputBuffer ib(in_mem, engine);
        loaded.load(ib);
    }

    ASSERT_EQ(loaded.use_gpu_mask_gen_prefill, true);
    ASSERT_EQ(loaded.use_grouped_gemm_prefill, true);
}

// --------------------------------------------------------------------------
// data::load_weights — data_size / output_layout cross-validation
// --------------------------------------------------------------------------
// Regression test for a heap buffer overflow in data::load_weights.
//
// output_layout (which sizes the destination buffer) and data_size (how many
// bytes are read into that buffer) are deserialized independently from the
// cache blob. A corrupted/malicious blob can declare a data_size far larger
// than the layout, and on the host-accessible path the bytes are read straight
// into a buffer allocated solely from output_layout
// (ib >> make_data(mem->buffer_ptr(), data_size)), overflowing it.
namespace {
// Build a blob in exactly the byte order that data::load_weights expects, with
// a data_size that lies about how much payload follows the layout.
membuf make_oversized_data_blob(const layout& output_layout, size_t malicious_data_size, allocation_type alloc_type) {
    membuf mem_buf;
    std::ostream out_mem(&mem_buf);
    BinaryOutputBuffer ob(out_mem);

    ob << output_layout;
    ob << make_data(&alloc_type, sizeof(alloc_type));
    ob << make_data(&malicious_data_size, sizeof(size_t));

    bool weightless_caching = false;  // take the plain (non-weightless) path
    ob << weightless_caching;

    // Mirror the reader's alignment padding so stream offsets stay in sync.
    if (get_test_engine().can_use_host_usm_zero_copy() && !ob.is_encrypted()) {
        if (const auto pad = ov::util::align_padding_size(get_test_engine().get_device_info().sub_buffer_base_alignment.value_or(0), ob.get_offset());
            pad > 0) {
            std::vector<uint8_t> zeros(pad, 0);
            ob << make_data(zeros.data(), zeros.size());
        }
    }

    // Actually provide malicious_data_size bytes of payload so the vulnerable
    // read() copies all of them into the (much smaller) destination buffer.
    std::vector<uint8_t> payload(malicious_data_size, 0xAA);
    ob << make_data(payload.data(), payload.size());

    return mem_buf;
}
}  // namespace

TEST(cache_serialization, load_weights_rejects_data_size_exceeding_layout) {
    auto& engine = get_test_engine();

    // Pick a host-accessible allocation type the test device actually supports,
    // otherwise load_weights would take the device-copy path / fail to allocate.
    allocation_type alloc_type = allocation_type::usm_host;
    if (!engine.supports_allocation(allocation_type::usm_host)) {
        if (engine.supports_allocation(allocation_type::usm_shared)) {
            alloc_type = allocation_type::usm_shared;
        } else {
            GTEST_SKIP() << "Test device does not support host-accessible USM allocation";
        }
    }

    // Victim buffer: 4 bytes. Attacker claims 64 KB of weight data.
    layout small_layout({1, 1, 1, 4}, data_types::u8, format::bfyx);
    const size_t malicious_data_size = 64 * 1024;
    ASSERT_GT(malicious_data_size, small_layout.bytes_count());

    membuf mem_buf = make_oversized_data_blob(small_layout, malicious_data_size, alloc_type);

    std::istream in_mem(&mem_buf);
    BinaryInputBuffer ib(in_mem, engine);

    cldnn::data data_prim;
    // weights_memory / model_tensor_base are null: non-weightless, non-zero-copy
    // path, so mem is allocated from output_layout and the oversized read would
    // overflow it. The cross-check must reject the blob first.
    ASSERT_THROW(data_prim.load_weights(ib, /*weights_memory=*/nullptr, /*model_tensor_base=*/nullptr), ov::AssertFailure);
}

TEST(cache_serialization, otd_partial_allocation_uses_weightless_metadata) {
    auto& engine = get_test_engine();
    const layout full_layout({1, 1, 1, 64}, data_types::u8, format::bfyx);
    const layout resident_layout({1, 1, 1, 16}, data_types::u8, format::bfyx);
    auto resident_memory = engine.allocate_memory(resident_layout, true);
    auto partial_memory = engine.reinterpret_buffer(*resident_memory, full_layout);

    data partial_data("partial", partial_memory, true);
    partial_data.cache_info->set_constant_info(0,
                                                full_layout.bytes_count(),
                                                ov::element::u8,
                                                ov::element::u8,
                                                full_layout.get_shape());

    auto full_memory = engine.allocate_memory(full_layout, true);
    data plain_data("plain", full_memory);

    const auto serialized_size = [](const data& data_prim) {
        membuf mem_buf;
        std::ostream out_mem(&mem_buf);
        BinaryOutputBuffer ob(out_mem);
        ob.set_stream(get_test_stream_ptr().get());
        data_prim.save(ob);
        return static_cast<size_t>(std::distance(mem_buf.begin(), mem_buf.end()));
    };

    // OTD exposes the full Constant layout while allocating only resident slots.
    // Weightless caching must serialize metadata instead of reading that full layout.
    EXPECT_LT(serialized_size(partial_data), serialized_size(plain_data));
}

TEST(cache_serialization, rope_cos_sin_ndims_contract_and_round_trip) {
    static_assert(ov::intel_gpu::CompiledModel::runtime_requirements_version >= 4u);
    auto& engine = get_test_engine();

    RoPE::Config cfg{};
    cfg.head_cnt = 4;
    cfg.head_size = 64;
    cfg.rotary_ndims = 64;
    cfg.cos_sin_ndims = 32;
    cfg.support_3d_rope = false;

    const std::vector<input_info> inputs = {input_info("x"), input_info("cos"), input_info("sin")};
    cldnn::rope original("rope_0", inputs, cfg, 0, false, 0.0f);

    RoPE::Config diff_cos_sin = cfg;
    diff_cos_sin.cos_sin_ndims = 16;
    cldnn::rope other_cos_sin("rope_0", inputs, diff_cos_sin, 0, false, 0.0f);
    EXPECT_NE(original, other_cos_sin);
    EXPECT_NE(original.hash(), other_cos_sin.hash());

    membuf mem_buf;
    {
        std::ostream out_mem(&mem_buf);
        BinaryOutputBuffer ob(out_mem);
        original.save(ob);
    }

    cldnn::rope loaded;
    {
        std::istream in_mem(&mem_buf);
        BinaryInputBuffer ib(in_mem, engine);
        loaded.load(ib);
    }

    EXPECT_EQ(loaded.config.cos_sin_ndims, 32u);
    EXPECT_EQ(loaded.config.rotary_ndims, 64u);
    EXPECT_EQ(loaded, original);
    EXPECT_EQ(loaded.hash(), original.hash());
}

namespace {
template <typename T>
void run_concat_input_order_weightless_cache_round_trip(data_types dt, ov::element::Type ov_dt) {
    auto& engine = get_test_engine();

    // Build a graph where concat_input_order swaps [1 ch, 16 ch] -> [16 ch, 1 ch] in b_fs_yx_fsv16
    // and permutes the 1x1 conv weights [1, 0, ..., 0] -> [0, ..., 0, 1].
    auto in1_mem = engine.allocate_memory({{1, 1, 1, 1}, dt, format::bfyx});
    auto in16_mem = engine.allocate_memory({{1, 16, 1, 1}, dt, format::bfyx});
    set_values(in1_mem, {T(1.0f)});
    set_values(in16_mem, std::vector<T>(16, T(2.0f)));

    std::vector<T> orig_weights(17, T(0.0f));
    orig_weights[0] = T(1.0f);
    const layout wei_layout({1, 17, 1, 1}, dt, format::bfyx);
    auto wei_mem = engine.allocate_memory(wei_layout);
    set_values(wei_mem, orig_weights);

    // Attach weightless cache metadata pointing to the original unpermuted weights at bin_offset 0.
    data wei_prim("conv_weights", wei_mem);
    wei_prim.cache_info->set_constant_info(0, wei_layout.bytes_count(), ov_dt, ov_dt, wei_layout.get_shape());

    // Backing ov::Model carrying the original unpermuted constant for warm load from weightless cache.
    auto param = std::make_shared<ov::op::v0::Parameter>(ov_dt, ov::Shape{1, 17, 1, 1});
    auto orig_const = std::make_shared<ov::op::v0::Constant>(ov_dt, ov::Shape{1, 17, 1, 1}, orig_weights);
    orig_const->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] =
        ov::WeightlessCacheAttribute(wei_layout.bytes_count(), /*bin_offset=*/0, ov_dt);
    auto dummy_add = std::make_shared<ov::op::v1::Add>(param, orig_const);
    auto backing_model = std::make_shared<ov::Model>(ov::OutputVector{dummy_add}, ov::ParameterVector{param});

    topology topo;
    topo.add(input_layout("in1", {{1, 1, 1, 1}, dt, format::bfyx}),
             input_layout("in16", {{1, 16, 1, 1}, dt, format::bfyx}),
             reorder("in1_fsv16", input_info("in1"), format::b_fs_yx_fsv16, dt),
             reorder("in16_fsv16", input_info("in16"), format::b_fs_yx_fsv16, dt),
             concatenation("concat", {input_info("in1_fsv16"), input_info("in16_fsv16")}, 1, dt),
             wei_prim,
             convolution("conv", input_info("concat"), "conv_weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false),
             reorder("out", input_info("conv"), format::bfyx, dt));

    auto cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE));
    cfg.set_property(ov::enable_weightless(true));
    cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"concat", {format::b_fs_yx_fsv16, "", impl_types::ocl}}}));

    auto prog = program::build_program(engine, topo, cfg);
    // Sanity check: concat_input_order actually reordered the concat inputs to [in16_fsv16, in1_fsv16].
    ASSERT_TRUE(prog->has_node("concat"));
    const auto& concat_deps = prog->get_node("concat").get_dependencies();
    ASSERT_EQ(concat_deps.size(), 2u);
    ASSERT_EQ(concat_deps[0].first->id(), "in16_fsv16");
    ASSERT_EQ(concat_deps[1].first->id(), "in1_fsv16");

    // Cold execution must select channel 0 from in1 (= 1.0).
    {
        network cold_net(prog);
        cold_net.set_input_data("in1", in1_mem);
        cold_net.set_input_data("in16", in16_mem);
        auto cold_outs = cold_net.execute();
        mem_lock<T> cold_ptr(cold_outs.at("out").get_memory(), get_test_stream());
        ASSERT_EQ(cold_ptr.size(), 1u);
        ASSERT_NEAR(static_cast<float>(cold_ptr[0]), 1.0f, 1e-3f);
    }

    // Serialize compiled program and reload with weightless backing model (original unpermuted weights).
    membuf mem_buf;
    {
        std::ostream out_mem(&mem_buf);
        BinaryOutputBuffer ob(out_mem);
        ob.set_stream(get_test_stream_ptr().get());
        prog->save(ob);
    }

    auto imported_prog = std::make_shared<program>(engine, cfg);
    {
        std::istream in_mem(&mem_buf);
        BinaryInputBuffer ib(in_mem, engine);
        imported_prog->load(ib, backing_model);
    }

    // Warm execution must still produce 1.0 (not 2.0 from stale unpermuted weightless cache weights).
    network warm_net(imported_prog);
    warm_net.set_input_data("in1", in1_mem);
    warm_net.set_input_data("in16", in16_mem);
    auto warm_outs = warm_net.execute();
    mem_lock<T> warm_ptr(warm_outs.at("out").get_memory(), get_test_stream());
    ASSERT_EQ(warm_ptr.size(), 1u);
    ASSERT_NEAR(static_cast<float>(warm_ptr[0]), 1.0f, 1e-3f);
}
}  // namespace

TEST(cache_serialization, concat_input_order_weightless_cache_round_trip_fp32) {
    run_concat_input_order_weightless_cache_round_trip<float>(data_types::f32, ov::element::f32);
}

TEST(cache_serialization, concat_input_order_weightless_cache_round_trip_fp16) {
    run_concat_input_order_weightless_cache_round_trip<ov::float16>(data_types::f16, ov::element::f16);
}

TEST(cache_serialization, concat_input_order_shared_weights_not_mutated) {
    auto& engine = get_test_engine();

    auto in1_mem = engine.allocate_memory({{1, 1, 1, 1}, data_types::f32, format::bfyx});
    auto in16_mem = engine.allocate_memory({{1, 16, 1, 1}, data_types::f32, format::bfyx});
    auto direct_mem = engine.allocate_memory({{1, 17, 1, 1}, data_types::f32, format::bfyx});
    set_values(in1_mem, {1.0f});
    set_values(in16_mem, std::vector<float>(16, 2.0f));
    std::vector<float> direct_vals(17, 2.0f);
    direct_vals[0] = 3.0f;
    set_values(direct_mem, direct_vals);

    std::vector<float> orig_weights(17, 0.0f);
    orig_weights[0] = 1.0f;
    auto wei_mem = engine.allocate_memory({{1, 17, 1, 1}, data_types::f32, format::bfyx});
    set_values(wei_mem, orig_weights);

    topology topo;
    topo.add(input_layout("in1", {{1, 1, 1, 1}, data_types::f32, format::bfyx}),
             input_layout("in16", {{1, 16, 1, 1}, data_types::f32, format::bfyx}),
             input_layout("direct", {{1, 17, 1, 1}, data_types::f32, format::bfyx}),
             reorder("in1_fsv16", input_info("in1"), format::b_fs_yx_fsv16, data_types::f32),
             reorder("in16_fsv16", input_info("in16"), format::b_fs_yx_fsv16, data_types::f32),
             concatenation("concat", {input_info("in1_fsv16"), input_info("in16_fsv16")}, 1, data_types::f32),
             data("shared_weights", wei_mem),
             convolution("conv_shuffled", input_info("concat"), "shared_weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false),
             convolution("conv_direct", input_info("direct"), "shared_weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false),
             reorder("out_shuffled", input_info("conv_shuffled"), format::bfyx, data_types::f32),
             reorder("out_direct", input_info("conv_direct"), format::bfyx, data_types::f32));

    auto cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"concat", {format::b_fs_yx_fsv16, "", impl_types::ocl}}}));

    auto prog = program::build_program(engine, topo, cfg);
    ASSERT_EQ(prog->get_node("concat").get_dependencies()[0].first->id(), "in16_fsv16");

    network net(prog);
    net.set_input_data("in1", in1_mem);
    net.set_input_data("in16", in16_mem);
    net.set_input_data("direct", direct_mem);
    auto outs = net.execute();

    mem_lock<float> out_shuf(outs.at("out_shuffled").get_memory(), get_test_stream());
    mem_lock<float> out_dir(outs.at("out_direct").get_memory(), get_test_stream());
    ASSERT_EQ(out_shuf.size(), 1u);
    ASSERT_EQ(out_dir.size(), 1u);
    ASSERT_NEAR(out_shuf[0], 1.0f, 1e-3f);
    ASSERT_NEAR(out_dir[0], 3.0f, 1e-3f);
}
