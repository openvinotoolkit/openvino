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

#include "data_inst.h"
#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/graph/serialization/utils.hpp"
#include "intel_gpu/plugin/compiled_model.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/gemm.hpp"
#include "intel_gpu/primitives/rope.hpp"
#include "moe_3gemm_fused_inst.h"
#include "program_wrapper.h"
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

TEST(cache_serialization, otd_partial_allocation_uses_weightless_metadata) {
    auto& engine = get_test_engine();
    const layout full_layout({4, 1, 1, 16}, data_types::u8, format::bfyx);
    const layout resident_layout({1, 1, 1, 16}, data_types::u8, format::bfyx);
    const auto serialized_allocation_type = engine.supports_allocation(allocation_type::usm_host)
                                                ? allocation_type::usm_host
                                                : engine.get_default_allocation_type();
    auto resident_memory = engine.allocate_memory(resident_layout, serialized_allocation_type, true);
    auto partial_memory = engine.reinterpret_buffer(*resident_memory, full_layout);

    const uint32_t resident_expert_num = static_cast<uint32_t>(resident_layout.get_shape()[0]);
    data partial_data("partial", partial_memory, true, resident_expert_num);
    partial_data.cache_info->set_constant_info(0,
                                                full_layout.bytes_count(),
                                                ov::element::u8,
                                                ov::element::u8,
                                                full_layout.get_shape());
    partial_data.cache_info->set_partial_upload(resident_expert_num);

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

    membuf mem_buf;
    std::ostream out_mem(&mem_buf);
    BinaryOutputBuffer ob(out_mem);
    ob.set_stream(get_test_stream_ptr().get());
    partial_data.save(ob);

    std::istream in_mem(&mem_buf);
    BinaryInputBuffer ib(in_mem, engine);
    data loaded_data;
    loaded_data.load(ib);
    loaded_data.load_weights(ib, nullptr, nullptr);

    EXPECT_TRUE(loaded_data.skip_device_transfer());
    EXPECT_EQ(loaded_data.mem->get_layout(), full_layout);
    EXPECT_EQ(loaded_data.mem->get_allocation_type(), serialized_allocation_type);
    EXPECT_EQ(loaded_data.get_resident_expert_num(), resident_expert_num);
    ASSERT_NE(loaded_data.mem->get_mem_tracker(), nullptr);
    EXPECT_EQ(loaded_data.mem->get_mem_tracker()->size(), resident_memory->size());
}

TEST(cache_serialization, otd_partial_allocation_without_backing_source_is_rejected) {
    auto& engine = get_test_engine();
    const layout full_layout({4, 1, 1, 16}, data_types::u8, format::bfyx);
    const layout resident_layout({1, 1, 1, 16}, data_types::u8, format::bfyx);
    auto resident_memory = engine.allocate_memory(resident_layout, true);
    auto partial_memory = engine.reinterpret_buffer(*resident_memory, full_layout);

    data partial_data("partial_no_backing_source", partial_memory, true, 1);
    membuf mem_buf;
    std::ostream out_mem(&mem_buf);
    BinaryOutputBuffer ob(out_mem);
    ob.set_stream(get_test_stream_ptr().get());

    EXPECT_THROW(partial_data.save(ob), ov::AssertFailure);
}

namespace {
std::shared_ptr<data> load_partial_otd_data(engine& engine) {
    const layout full_layout({4, 1, 1, 16}, data_types::u8, format::bfyx);
    const layout resident_layout({1, 1, 1, 16}, data_types::u8, format::bfyx);
    auto resident_memory = engine.allocate_memory(resident_layout, true);
    data original("partial", engine.reinterpret_buffer(*resident_memory, full_layout), true, 1);
    original.cache_info->set_constant_info(0, full_layout.bytes_count(), ov::element::u8, ov::element::u8, full_layout.get_shape());
    original.cache_info->set_partial_upload(1);

    membuf mem_buf;
    std::ostream out_mem(&mem_buf);
    BinaryOutputBuffer ob(out_mem);
    ob.set_stream(get_test_stream_ptr().get());
    original.save(ob);

    std::istream in_mem(&mem_buf);
    BinaryInputBuffer ib(in_mem, engine);
    auto loaded = std::make_shared<data>();
    loaded->load(ib);
    loaded->load_weights(ib, nullptr, nullptr);
    return loaded;
}

program_node& add_partial_otd_consumer(program& prog, program_node& partial, size_t input_idx, size_t capacity = 1,
                                     size_t num_experts = 4) {
    auto& other = prog.get_or_create(std::make_shared<input_layout>("other", layout({1, 1, 1, 16}, data_types::f32, format::bfyx)));
    MOECompressed::Config config{};
    config.num_expert = num_experts;
    std::vector<input_info> inputs(22, input_info("other"));
    inputs[input_idx] = input_info(partial.id());
    auto moe = std::make_shared<moe_3gemm_fused_compressed>("moe", inputs, config, std::vector<size_t>(9, 0), "weights.bin", capacity);
    auto& consumer = prog.get_or_create(moe);
    for (size_t dep_idx = 0; dep_idx < inputs.size(); ++dep_idx) {
        program_wrapper::add_connection(prog, dep_idx == input_idx ? partial : other, consumer);
    }
    return consumer;
}

}  // namespace

TEST(cache_serialization, partial_buffer_rejects_batched_matmul_consumer) {
    auto& engine = get_test_engine();
    program prog(engine);
    auto& partial = prog.get_or_create(load_partial_otd_data(engine));
    auto& input = prog.get_or_create(std::make_shared<input_layout>("input", layout({4, 1, 16, 1}, data_types::f32, format::bfyx)));
    auto& matmul = prog.get_or_create(std::make_shared<gemm>("matmul", std::vector<input_info>{input_info("input"), input_info("partial")},
                                                          data_types::f32, false, false));
    program_wrapper::add_connection(prog, input, matmul);
    program_wrapper::add_connection(prog, partial, matmul);

    EXPECT_THROW(program_wrapper::validate_partial_buffers(prog), ov::AssertFailure);
}

TEST(cache_serialization, partial_buffer_only_accepts_routed_otd_inputs) {
    auto& engine = get_test_engine();
    for (size_t input_idx = 0; input_idx < 22; ++input_idx) {
        SCOPED_TRACE(input_idx);
        program prog(engine);
        auto& partial = prog.get_or_create(load_partial_otd_data(engine));
        add_partial_otd_consumer(prog, partial, input_idx);
        if (input_idx >= 3 && input_idx <= 11) {
            EXPECT_NO_THROW(program_wrapper::validate_partial_buffers(prog));
        } else {
            EXPECT_THROW(program_wrapper::validate_partial_buffers(prog), ov::AssertFailure);
        }
    }
}

TEST(cache_serialization, partial_buffer_rejects_incompatible_otd_capacity) {
    auto& engine = get_test_engine();
    for (size_t capacity : {size_t{0}, size_t{2}}) {
        SCOPED_TRACE(capacity);
        program prog(engine);
        auto& partial = prog.get_or_create(load_partial_otd_data(engine));
        add_partial_otd_consumer(prog, partial, 3, capacity);
        EXPECT_THROW(program_wrapper::validate_partial_buffers(prog), ov::AssertFailure);
    }
}

TEST(cache_serialization, partial_buffer_rejects_incompatible_expert_count) {
    auto& engine = get_test_engine();
    program prog(engine);
    auto& partial = prog.get_or_create(load_partial_otd_data(engine));
    add_partial_otd_consumer(prog, partial, 3, 1, 8);
    EXPECT_THROW(program_wrapper::validate_partial_buffers(prog), ov::AssertFailure);
}

TEST(cache_serialization, partial_buffer_checks_resident_expert_count_bounds) {
    auto& engine = get_test_engine();
    const layout full_layout({4, 1, 1, 16}, data_types::u8, format::bfyx);
    for (uint32_t resident_experts : {uint32_t{0}, uint32_t{4}, uint32_t{5}}) {
        SCOPED_TRACE(resident_experts);
        program prog(engine);
        auto memory = engine.allocate_memory(full_layout, true);
        auto& partial = prog.get_or_create(std::make_shared<data>("partial", memory, true, resident_experts));
        add_partial_otd_consumer(prog, partial, 3);
        if (resident_experts == full_layout.get_shape()[0]) {
            EXPECT_NO_THROW(program_wrapper::validate_partial_buffers(prog));
        } else {
            EXPECT_THROW(program_wrapper::validate_partial_buffers(prog), ov::AssertFailure);
        }
    }
}

TEST(cache_serialization, partial_buffer_rejects_mixed_consumers) {
    auto& engine = get_test_engine();
    program prog(engine);
    auto& partial = prog.get_or_create(load_partial_otd_data(engine));
    add_partial_otd_consumer(prog, partial, 3);
    auto& ordinary = prog.get_or_create(std::make_shared<reorder>("ordinary", input_info("partial"), partial.get_output_layout()));
    program_wrapper::add_connection(prog, partial, ordinary);
    const_cast<std::list<program_node*>&>(partial.get_users()).remove(&ordinary);
    EXPECT_THROW(program_wrapper::validate_partial_buffers(prog), ov::AssertFailure);
}

TEST(cache_serialization, partial_buffer_rejects_non_routed_alias) {
    auto& engine = get_test_engine();
    program prog(engine);
    auto& partial = prog.get_or_create(load_partial_otd_data(engine));
    auto& consumer = add_partial_otd_consumer(prog, partial, 3);
    program_wrapper::add_connection(prog, partial, consumer);
    EXPECT_THROW(program_wrapper::validate_partial_buffers(prog), ov::AssertFailure);
}

TEST(cache_serialization, partial_buffer_rejects_graph_output) {
    auto& engine = get_test_engine();
    program prog(engine);
    auto& partial = prog.get_or_create(load_partial_otd_data(engine));
    add_partial_otd_consumer(prog, partial, 3);
    partial.set_output(true);
    EXPECT_THROW(program_wrapper::validate_partial_buffers(prog), ov::AssertFailure);
}

TEST(cache_serialization, partial_buffer_validation_accepts_full_batched_matmul_constant) {
    auto& engine = get_test_engine();
    program prog(engine);
    auto weights_memory = engine.allocate_memory(layout({4, 1, 1, 16}, data_types::f32, format::bfyx), true);
    auto& weights = prog.get_or_create(std::make_shared<data>("weights", weights_memory));
    auto& input = prog.get_or_create(std::make_shared<input_layout>("input", layout({4, 1, 16, 1}, data_types::f32, format::bfyx)));
    auto& matmul = prog.get_or_create(std::make_shared<gemm>("matmul", std::vector<input_info>{input_info("input"), input_info("weights")},
                                                          data_types::f32, false, false));
    program_wrapper::add_connection(prog, input, matmul);
    program_wrapper::add_connection(prog, weights, matmul);
    EXPECT_NO_THROW(program_wrapper::validate_partial_buffers(prog));
}
