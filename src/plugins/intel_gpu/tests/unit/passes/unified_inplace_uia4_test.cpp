// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA-4: interval aware memory pool (pool level tests; graph level tests are appended further down).
//
//   P1  a block is shared by two unified requests only when their intervals are disjoint; overlapping intervals get distinct blocks
//   P2  an invalid interval of either side is [0, inf) in a unified request (fail closed), a legacy user on the block counts as invalid too
//   P3  same storage class or same node never share a block even with disjoint intervals
//   P4  release of the FIRST user of a freshly created block frees the record (no from_memory_pool guard)
//   P5  ABA: releasing a stale handle of an erased record never touches the records created afterwards
//   P6  clear_pool_for_network erases the tracker index
//   P7  null request == legacy behaviour of the restriction-only pool
//   P8  padded pool: z / w take part in the key, padded axes need equal sizes, byte check
//   P9  dynamic pinning guard (opt-in)
#include "test_utils.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <deque>
#include <set>
#include <vector>

#include "alias_analysis.h"
#include "exec_axis.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/softmax.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/memory_pool.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/core.hpp"
#include "primitive_inst.h"
#include "program_node.h"
#include "program_wrapper.h"

using namespace cldnn;
using namespace ::tests;
using ov::intel_gpu::MemoryOptMode;

#define REQUIRE_OCL(eng)                                                                    \
    if ((eng).type() != engine_types::ocl || (eng).runtime_type() != runtime_types::ocl) { \
        GTEST_SKIP() << "the interval pool requires the OCL backend (uncovered on this engine)"; \
    }

namespace {

pool_request req(uint32_t uid, uint32_t cls, uint32_t birth, uint32_t death, bool valid = true, bool inf = false, uint32_t total = 100) {
    pool_request r;
    r.tkey = tensor_key::make(uid, tensor_space::output, 0);
    if (cls != 0) {
        r.class_root = tensor_key::make(cls, tensor_space::output, 0);
    }
    r.interval.birth = birth;
    r.interval.death = death;
    r.interval.death_inf = inf;
    r.interval.valid = valid;
    r.total_exec_len = total;
    return r;
}

layout flat(int64_t n, data_types dt = data_types::f32) {
    return layout{ov::PartialShape{1, n, 8, 8}, dt, format::bfyx};
}

const void* handle_of(const memory::ptr& m) {
    return m->get_internal_params().mem;
}

struct pool_fixture : ::testing::Test {
    engine& eng = get_test_engine();
    ExecutionConfig config = get_test_default_config(eng);
    memory_restricter<uint32_t> none;
    allocation_type type = eng.get_preferred_memory_allocation_type();

    memory::ptr get(memory_pool& pool, const layout& l, size_t uid, const pool_request* r, bool dyn = false) {
        return pool.get_memory(l, "n" + std::to_string(uid), uid, 0, none, type, true, true, dyn, r);
    }
};

}  // namespace

TEST_F(pool_fixture, P1_block_shared_only_with_disjoint_intervals) {
    memory_pool pool(eng, config);
    const auto ra = req(1, 0, 0, 3);
    auto a = get(pool, flat(16), 1, &ra);
    const auto rb = req(2, 0, 4, 6);  // disjoint
    auto b = get(pool, flat(16), 2, &rb);
    EXPECT_EQ(handle_of(a), handle_of(b)) << "disjoint intervals must reuse the block";
    EXPECT_EQ(pool.get_non_padded_pool_size(), 1u);

    const auto rc = req(3, 0, 5, 9);  // overlaps b ([4,6])
    auto c = get(pool, flat(16), 3, &rc);
    EXPECT_NE(handle_of(a), handle_of(c)) << "overlapping intervals must not share";
    EXPECT_EQ(pool.get_non_padded_pool_size(), 2u);

    const auto rd = req(4, 0, 10, 12);  // disjoint from everything: reuses the first block that has no conflict
    auto d = get(pool, flat(16), 4, &rd);
    EXPECT_TRUE(handle_of(d) == handle_of(a) || handle_of(d) == handle_of(c));
    EXPECT_EQ(pool.get_non_padded_pool_size(), 2u);
}

TEST_F(pool_fixture, P1b_touching_intervals_conflict_closed_interval) {
    memory_pool pool(eng, config);
    const auto ra = req(1, 0, 0, 3);
    auto a = get(pool, flat(16), 1, &ra);
    const auto rb = req(2, 0, 3, 5);  // position 3 is used by both: closed intervals overlap
    auto b = get(pool, flat(16), 2, &rb);
    EXPECT_NE(handle_of(a), handle_of(b));
}

TEST_F(pool_fixture, P2_invalid_interval_fails_closed_both_directions) {
    memory_pool pool(eng, config);
    const auto ra = req(1, 0, 0, 3);
    auto a = get(pool, flat(16), 1, &ra);
    const auto rinv = req(2, 0, 50, 60, /*valid=*/false);
    auto b = get(pool, flat(16), 2, &rinv);
    EXPECT_NE(handle_of(a), handle_of(b)) << "invalid request interval is [0, inf)";

    // an invalid user on a block blocks every later (valid) request
    const auto rc = req(3, 0, 70, 80);
    auto c = get(pool, flat(16), 3, &rc);
    EXPECT_NE(handle_of(c), handle_of(b));
    EXPECT_EQ(handle_of(c), handle_of(a)) << "the valid, disjoint user [0,3] still accepts a request [70,80]";

    // legacy user (no request) on a block: a unified request counts it as [0, inf)
    memory_pool pool2(eng, config);
    auto l = get(pool2, flat(16), 1, nullptr);
    const auto rd = req(2, 0, 90, 95);
    auto d = get(pool2, flat(16), 2, &rd);
    EXPECT_NE(handle_of(l), handle_of(d));
}

TEST_F(pool_fixture, P3_same_class_or_same_node_never_share) {
    memory_pool pool(eng, config);
    const auto ra = req(1, /*cls=*/9, 0, 2);
    auto a = get(pool, flat(16), 1, &ra);
    const auto rb = req(2, /*cls=*/9, 10, 12);  // same class root, disjoint
    auto b = get(pool, flat(16), 2, &rb);
    EXPECT_NE(handle_of(a), handle_of(b));
    const auto rc = req(1, 0, 20, 22);  // same uid (another port / internal buffer of node 1)
    auto c = get(pool, flat(16), 1, &rc);
    EXPECT_NE(handle_of(a), handle_of(c));
}

TEST_F(pool_fixture, P4_first_user_of_new_block_is_released) {
    memory_pool pool(eng, config);
    const auto ra = req(1, 0, 0, 3);
    auto a = get(pool, flat(16), 1, &ra);
    ASSERT_FALSE(a->from_memory_pool) << "a freshly created block does not carry the flag";
    EXPECT_EQ(pool.user_count(0), 1u);
    EXPECT_EQ(pool.live_index_size(), 1u);
    pool.release_memory(a.get(), 1, "n1", 0);
    EXPECT_EQ(pool.user_count(0), 0u) << "no ghost user";
    EXPECT_EQ(pool.get_non_padded_pool_size(), 0u);
    EXPECT_EQ(pool.live_index_size(), 0u);

    // reuse branch: two users, release one by one
    auto b = get(pool, flat(16), 2, &ra);
    const auto rb = req(3, 0, 5, 6);
    auto c = get(pool, flat(16), 3, &rb);
    ASSERT_TRUE(c->from_memory_pool);
    pool.release_memory(b.get(), 2, "n2", 0);
    EXPECT_EQ(pool.user_count(0), 1u);
    EXPECT_EQ(pool.get_non_padded_pool_size(), 1u);
    pool.release_memory(c.get(), 3, "n3", 0);
    EXPECT_EQ(pool.user_count(0), 0u);
    EXPECT_EQ(pool.live_index_size(), 0u);
}

TEST_F(pool_fixture, P5_stale_handle_release_does_not_touch_new_records) {
    memory_pool pool(eng, config);
    const auto ra = req(1, 0, 0, 3);
    auto a = get(pool, flat(16), 1, &ra);
    pool.release_memory(a.get(), 1, "n1", 0);  // record of `a` erased, `a` (and its tracker) stays alive here
    std::vector<memory::ptr> held;
    for (uint32_t u = 10; u < 40; ++u) {
        const auto r = req(u, 0, u, u + 1);
        held.push_back(get(pool, flat(16), u, &r));
    }
    const size_t users = pool.user_count(0);
    const size_t idx = pool.live_index_size();
    // stale handle, even with a uid that exists in a live record: the index misses, nothing is erased
    pool.release_memory(a.get(), 10, "n10", 0);
    pool.release_memory(a.get(), 1, "n1", 0);
    EXPECT_EQ(pool.user_count(0), users);
    EXPECT_EQ(pool.live_index_size(), idx);

    // a destroyed tracker whose address may be recycled by later allocations: the erased record left no index entry behind
    {
        const auto rt = req(100, 0, 90, 91);
        auto tmp = get(pool, flat(48), 100, &rt);
        pool.release_memory(tmp.get(), 100, "n100", 0);
    }
    for (int i = 0; i < 8; ++i) {
        const auto r = req(200 + i, 0, 95, 96);
        held.push_back(get(pool, flat(48), 200 + i, &r));
    }
    EXPECT_EQ(pool.live_index_size(), pool.get_non_padded_pool_size());
}

TEST_F(pool_fixture, P6_clear_pool_for_network_erases_index) {
    memory_pool pool(eng, config);
    const auto ra = req(1, 0, 0, 3);
    auto a = get(pool, flat(16), 1, &ra);
    const auto rb = req(2, 0, 2, 4);
    auto b = get(pool, flat(32), 2, &rb);
    EXPECT_EQ(pool.live_index_size(), 2u);
    pool.clear_pool_for_network(0);
    EXPECT_EQ(pool.live_index_size(), 0u);
    EXPECT_EQ(pool.get_non_padded_pool_size(), 0u);
    pool.release_memory(a.get(), 1, "n1", 0);  // must not crash
    pool.release_memory(b.get(), 2, "n2", 0);
}

TEST_F(pool_fixture, P7_null_request_keeps_the_restriction_only_behaviour) {
    memory_pool pool(eng, config);
    auto a = get(pool, flat(16), 1, nullptr);
    auto b = get(pool, flat(16), 2, nullptr);  // no restriction, no request: shares
    EXPECT_EQ(handle_of(a), handle_of(b));
    memory_restricter<uint32_t> r;
    r.insert(1);
    auto c = pool.get_memory(flat(16), "n3", 3, 0, r, type, true, true, false, nullptr);
    EXPECT_NE(handle_of(a), handle_of(c)) << "a restriction hit separates the users";
    // a unified request still honours restrictions
    const auto rq = req(4, 0, 100, 101);
    auto d = pool.get_memory(flat(16), "n4", 4, 0, r, type, true, true, false, &rq);
    EXPECT_NE(handle_of(a), handle_of(d));
}

TEST_F(pool_fixture, P8_padded_pool_key_contains_z_and_w_and_checks_padded_axes) {
    memory_pool pool(eng, config);
    const padding pad({0, 0, 0, 1, 1}, {0, 0, 0, 1, 1});
    const layout z2{ov::PartialShape{1, 4, 2, 6, 6}, data_types::f32, format::bfzyx, pad};
    const layout z4{ov::PartialShape{1, 4, 4, 6, 6}, data_types::f32, format::bfzyx, pad};
    auto a = get(pool, z2, 1, nullptr);
    auto b = get(pool, z4, 2, nullptr);
    EXPECT_NE(handle_of(a), handle_of(b)) << "z = 2 block must not serve z = 4";
    EXPECT_GE(b->size(), z4.bytes_count());

    // smaller feature on a block, no padding on f: reuse is fine (HEAD behaviour); with padding on f the sizes must be equal
    const padding padf({0, 1, 0, 0}, {0, 1, 0, 0});
    const layout f8{ov::PartialShape{1, 8, 6, 6}, data_types::f32, format::bfyx, padf};
    const layout f4{ov::PartialShape{1, 4, 6, 6}, data_types::f32, format::bfyx, padf};
    auto c = get(pool, f8, 3, nullptr);
    auto d = get(pool, f4, 4, nullptr);
    EXPECT_NE(handle_of(c), handle_of(d)) << "padded feature axis: sizes must be equal";
    auto e = get(pool, f8, 5, nullptr);
    EXPECT_EQ(handle_of(c), handle_of(e)) << "equal padded layouts share a block";
}

// The pinning guard is unconditional: it acts when a unified (interval carrying) request of a dynamic tensor is long lived (death_inf or span > total/8).
// "guard off" below is a unified request whose total_exec_len is made huge so that the guard condition does not hold (intervals and class roots stay
// identical, so the conflict check behaves as before). A death_inf request cannot be unguarded this way; the arms that use it ignore the result.
static const pool_request* R(const pool_request& r, bool guard_on) {
    if (guard_on) {
        return &r;
    }
    static std::deque<pool_request> keep;
    keep.push_back(r);
    keep.back().total_exec_len = 1u << 30;
    return &keep.back();
}

TEST_F(pool_fixture, P9_pinning_guard_refuses_oversized_blocks_to_long_lived_dynamic_requests) {
    auto run = [&](bool guard /* true: guard condition holds, false: unified request with the guard condition disabled */) {
        ExecutionConfig cfg = get_test_default_config(eng);
        memory_pool pool(eng, cfg);
        const auto big = req(1, 0, 0, 3);
        auto a = get(pool, flat(48), 1, R(big, guard), /*dyn=*/true);
        // long lived (> 1/8 of the axis): 32/48 passes the 0.5 threshold, but 48 > 32 * 9/8
        const auto longlived = req(2, 0, 10, 90, true, false, /*total=*/100);
        auto b = get(pool, flat(32), 2, R(longlived, guard), true);
        // short lived: unaffected
        const auto shortlived = req(3, 0, 20, 22, true, false, 100);
        auto c = get(pool, flat(32), 3, R(shortlived, guard), true);
        // infinite lifetime counts as long lived
        const auto forever = req(4, 0, 50, 0, true, /*inf=*/true, 100);
        auto d = get(pool, flat(32), 4, R(forever, guard), true);
        return std::make_tuple(handle_of(a) == handle_of(b), handle_of(a) == handle_of(c), handle_of(a) == handle_of(d));
    };
    const auto off = run(false);
    EXPECT_TRUE(std::get<0>(off)) << "guard off: the long lived request takes the oversized block";
    const auto on = run(true);
    EXPECT_FALSE(std::get<0>(on)) << "guard on: the long lived request must not pin the oversized block";
    EXPECT_TRUE(std::get<1>(on)) << "guard on: a short lived request still shares";
    EXPECT_FALSE(std::get<2>(on)) << "guard on: death_inf counts as long lived";
    // static requests are never guarded
    ExecutionConfig cfg = get_test_default_config(eng);
    memory_pool pool(eng, cfg);
    const auto big = req(1, 0, 0, 3);
    auto a = get(pool, flat(48), 1, &big, false);
    const auto longlived = req(2, 0, 10, 90, true, false, 100);
    auto b = get(pool, flat(32), 2, &longlived, false);
    EXPECT_EQ(handle_of(a), handle_of(b));
}

// Pinning guard refinement (later-tenant exemption). A long-lived dynamic request that sits in a hole between existing tenants of an oversized block does not
// extend the occupied span of the block: refusing it would add a block while the old one stays alive (sd15unet skip connections).
TEST_F(pool_fixture, P10a_pinning_guard_accepts_oversized_block_when_a_later_tenant_exists) {
    auto run = [&](bool guard /* true: guard condition holds, false: unified request with the guard condition disabled */) {
        ExecutionConfig cfg = get_test_default_config(eng);
        memory_pool pool(eng, cfg);
        const auto early = req(1, 0, 0, 3);
        auto a = get(pool, flat(48), 1, R(early, guard), /*dyn=*/true);
        const auto late = req(2, 0, 95, 99);
        auto z = get(pool, flat(48), 2, R(late, guard), true);
        EXPECT_EQ(handle_of(a), handle_of(z)) << "setup: the two tenants share the block";
        // long lived (80 > 100/8), 32/48 passes the 0.5 threshold, 48 > 32 * 9/8: the plain guard refuses the block
        const auto longlived = req(3, 0, 10, 90);
        auto r = get(pool, flat(32), 3, R(longlived, guard), true);
        return std::make_pair(handle_of(a) == handle_of(r), pool.get_non_padded_pool_size());
    };
    const auto off = run(false);
    const auto on = run(true);
    EXPECT_TRUE(off.first);
    EXPECT_EQ(off.second, 1u);
    EXPECT_TRUE(on.first) << "guard on: a request with a later tenant must take the block (a new block would be a pure net increase)";
    EXPECT_EQ(on.second, off.second) << "guard on must not add a block over guard off here";
}

TEST_F(pool_fixture, P10b_pinning_guard_still_refuses_request_that_extends_the_block_span) {
    // Qwen3 SDPA 4K shape: a long tensor placed after the existing users of the block would pin it while later short-lived tenants arrive.
    auto run = [&](bool guard /* true: guard condition holds, false: unified request with the guard condition disabled */) {
        ExecutionConfig cfg = get_test_default_config(eng);
        memory_pool pool(eng, cfg);
        const auto early = req(1, 0, 0, 3);
        auto a = get(pool, flat(48), 1, R(early, guard), true);
        const auto longlived = req(2, 0, 10, 90);
        auto r = get(pool, flat(32), 2, R(longlived, guard), true);
        const auto t1 = req(3, 0, 20, 22);
        auto s1 = get(pool, flat(32), 3, R(t1, guard), true);
        const auto t2 = req(4, 0, 30, 32);
        auto s2 = get(pool, flat(48), 4, R(t2, guard), true);
        return std::make_tuple(handle_of(a) == handle_of(r), handle_of(a) == handle_of(s1), handle_of(a) == handle_of(s2), pool.get_non_padded_pool_size());
    };
    const auto off = run(false);
    EXPECT_TRUE(std::get<0>(off));
    EXPECT_FALSE(std::get<1>(off));
    EXPECT_FALSE(std::get<2>(off));
    EXPECT_EQ(std::get<3>(off), 3u) << "guard off: 48 + 32 + 48";
    const auto on = run(true);
    EXPECT_FALSE(std::get<0>(on)) << "the long lived request does not pin the shared block";
    EXPECT_TRUE(std::get<1>(on));
    EXPECT_TRUE(std::get<2>(on));
    EXPECT_EQ(std::get<3>(on), 2u) << "guard on: 48 shared by the later tenants + 32";
}

TEST_F(pool_fixture, P10c_pinning_guard_exemption_needs_a_later_tenant_with_known_intervals) {
    ExecutionConfig cfg = get_test_default_config(eng);
    {   // a tenant only after the request is enough: the block is already occupied past the end of the request
        memory_pool pool(eng, cfg);
        const auto late = req(1, 0, 95, 99);
        auto z = get(pool, flat(48), 1, &late, true);
        const auto longlived = req(2, 0, 10, 90);
        auto r = get(pool, flat(32), 2, &longlived, true);
        EXPECT_EQ(handle_of(z), handle_of(r));
    }
    {   // a later tenant that lives forever is still a tenant after the request
        memory_pool pool(eng, cfg);
        const auto early = req(1, 0, 0, 3);
        auto a = get(pool, flat(48), 1, &early, true);
        const auto forever = req(2, 0, 95, 0, true, /*inf=*/true);
        auto z = get(pool, flat(48), 2, &forever, true);
        EXPECT_EQ(handle_of(a), handle_of(z));
        const auto longlived = req(3, 0, 10, 90);
        auto r = get(pool, flat(32), 3, &longlived, true);
        EXPECT_EQ(handle_of(a), handle_of(r));
    }
    {   // a request with an infinite death never gets the exemption
        // NOTE: the conflict check alone would also refuse it here (death_inf overlaps every tenant); conflict-check backstop, does NOT test the exemption; no distinguishing construction exists, see P10c2.
        memory_pool pool(eng, cfg);
        const auto early = req(1, 0, 0, 3);
        auto a = get(pool, flat(48), 1, &early, true);
        const auto late = req(2, 0, 95, 99);
        auto z = get(pool, flat(48), 2, &late, true);
        const auto forever = req(3, 0, 10, 0, true, /*inf=*/true);
        auto r = get(pool, flat(32), 3, &forever, true);
        EXPECT_NE(handle_of(a), handle_of(r));
        (void)z;
    }
    {   // NOTE: conflict check backstop, does NOT test the exemption (the overlap is refused with or without it); no distinguishing construction exists, see P10c2.
        // an exempted request must still respect overlaps: here it overlaps a tenant, so it cannot take the block
        memory_pool pool(eng, cfg);
        const auto early = req(1, 0, 0, 3);
        auto a = get(pool, flat(48), 1, &early, true);
        const auto late = req(2, 0, 95, 99);
        auto z = get(pool, flat(48), 2, &late, true);
        const auto longlived = req(3, 0, 2, 96);  // overlaps both tenants
        auto r = get(pool, flat(32), 3, &longlived, true);
        EXPECT_NE(handle_of(a), handle_of(r));
        (void)z;
    }
}

// P10c (c)/(d) are backstopped by the conflict check: a request with death_inf or one overlapping a tenant is refused with or without the exemption,
// and no construction separates the two (a later tenant always overlaps death_inf; an unknown-interval tenant overlaps everything). This control only
// documents that the guard keeps refusing a long-lived request that has no later tenant.
TEST_F(pool_fixture, P10c2_control_guard_still_refuses_without_later_tenant_for_infinite_death) {
    ExecutionConfig cfg = get_test_default_config(eng);
    memory_pool pool(eng, cfg);
    const auto early = req(1, 0, 0, 3);
    auto a = get(pool, flat(48), 1, &early, true);
    const auto forever = req(2, 0, 10, 0, true, /*inf=*/true);
    auto r = get(pool, flat(32), 2, &forever, true);
    EXPECT_NE(handle_of(a), handle_of(r));
}

// Regression for the unconditional guard (SDPA 4K pinning shape): an unified dynamic request that lives long and has no later tenant must be refused an
// oversized block; the same request without a unified request (legacy) takes it.
TEST_F(pool_fixture, P10f_unconditional_guard_refuses_oversized_block_for_unified_dynamic_request_without_later_tenant) {
    ExecutionConfig cfg = get_test_default_config(eng);
    const auto early = req(1, 0, 0, 3);
    const auto longlived = req(2, 0, 10, 90);
    {
        memory_pool pool(eng, cfg);
        auto a = get(pool, flat(48), 1, &early, true);
        auto r = get(pool, flat(32), 2, &longlived, true);
        EXPECT_NE(handle_of(a), handle_of(r)) << "unified request: no pinning of the 48-block by a long-lived 32";
        EXPECT_EQ(pool.get_non_padded_pool_size(), 2u);
    }
    {
        memory_pool pool(eng, cfg);
        auto a = get(pool, flat(48), 1, nullptr, true);
        auto r = get(pool, flat(32), 2, nullptr, true);
        EXPECT_EQ(handle_of(a), handle_of(r)) << "legacy (request-less) call is not guarded";
    }
}

// P10d CHARACTERISES THE CURRENT BEHAVIOUR (not a desired outcome): the later-tenant exemption can be worse than the plain guard.
// 48 B block {early[0,3], late[95,99]}, long[10,90] asks 32 B, then t2[30,32] asks 48 B.
//   exemption (current):  long takes the block, t2 needs a new block: 2 x 48 = 96 B
//   plain guard reference: long creates a 32 B block, t2 fits the big block: 48 + 32 = 80 B
// The code has no switch for 'plain guard', so the reference arrangement is built by hand: long is placed first and therefore gets its own 32 B
// block (nothing to pin yet), then early, late and t2 arrive. guard-off gives the same total as the exemption.
TEST_F(pool_fixture, P10d_CHARACTERISES_CURRENT_exemption_may_cost_more_than_plain_guard) {
    // block bytes: a block is as large as the layout that created it
    auto total_bytes = [&](const std::vector<std::pair<const void*, size_t>>& created) {
        std::set<const void*> seen;
        size_t sum = 0;
        for (const auto& [h, b] : created) {
            if (seen.insert(h).second) sum += b;
        }
        return sum;
    };
    const size_t b48 = flat(48).bytes_count(), b32 = flat(32).bytes_count();
    auto run = [&](bool guard /* true: guard condition holds, false: unified request with the guard condition disabled */, bool long_first_in_own_block) {
        ExecutionConfig cfg = get_test_default_config(eng);
        memory_pool pool(eng, cfg);
        std::vector<std::pair<const void*, size_t>> created;
        const auto early = req(1, 0, 0, 3);
        const auto late = req(2, 0, 95, 99);
        const auto longlived = req(3, 0, 10, 90);
        const auto t2 = req(4, 0, 30, 32);
        memory::ptr a, z, r, s2;
        if (long_first_in_own_block) {
            // plain guard arrangement: long gets its own 32 B block (born first so that it cannot see the big block), then the rest
            r = get(pool, flat(32), 3, R(longlived, guard), true);
            created.emplace_back(handle_of(r), b32);
            a = get(pool, flat(48), 1, R(early, guard), true);
            created.emplace_back(handle_of(a), b48);
            z = get(pool, flat(48), 2, R(late, guard), true);
            created.emplace_back(handle_of(z), b48);
        } else {
            a = get(pool, flat(48), 1, R(early, guard), true);
            created.emplace_back(handle_of(a), b48);
            z = get(pool, flat(48), 2, R(late, guard), true);
            created.emplace_back(handle_of(z), b48);
            r = get(pool, flat(32), 3, R(longlived, guard), true);
            created.emplace_back(handle_of(r), b32);
        }
        s2 = get(pool, flat(48), 4, R(t2, guard), true);
        created.emplace_back(handle_of(s2), b48);
        return std::make_tuple(total_bytes(created), pool.get_non_padded_pool_size(), handle_of(a) == handle_of(r), handle_of(a) == handle_of(s2));
    };
    const auto guard_off = run(false, false);
    const auto exempt = run(true, false);
    const auto plain = run(true, true);
    std::cout << "[P10d] bytes: guard off " << std::get<0>(guard_off) << ", exemption (current) " << std::get<0>(exempt)
              << ", plain-guard arrangement " << std::get<0>(plain) << "  (48 B = " << b48 << ", 32 B = " << b32 << ")" << std::endl;
    EXPECT_TRUE(std::get<2>(exempt)) << "exemption: long takes the oversized block";
    EXPECT_FALSE(std::get<3>(exempt)) << "exemption: t2 cannot use the block any more";
    EXPECT_EQ(std::get<0>(exempt), 2 * b48) << "characterises the current behaviour: 96 B-equivalent";
    EXPECT_EQ(std::get<0>(guard_off), 2 * b48) << "guard off gives the same as the exemption";
    EXPECT_EQ(std::get<0>(plain), b48 + b32) << "plain guard arrangement: 80 B-equivalent (long in its own block, t2 in the big block)";
    EXPECT_GT(std::get<0>(exempt), std::get<0>(plain)) << "the heuristic can be worse than the plain guard (CHARACTERISATION, not an expectation)";
}

// C-3: a later tenant leaves again (grow / shrink / re-fetch). The request accepted because of it keeps the block; only the benefit is lost, never
// correctness: the pool total equals the guard-off result for the same step.
TEST_F(pool_fixture, P10e_later_tenant_leaves_request_keeps_block_pool_total_equals_guard_off) {
    auto run = [&](bool guard /* true: guard condition holds, false: unified request with the guard condition disabled */) {
        ExecutionConfig cfg = get_test_default_config(eng);
        memory_pool pool(eng, cfg);
        const auto early = req(1, 0, 0, 3);
        auto a = get(pool, flat(48), 1, R(early, guard), true);
        const auto late = req(2, 0, 95, 99);
        auto z = get(pool, flat(48), 2, R(late, guard), true);
        const auto longlived = req(3, 0, 10, 90);
        auto r = get(pool, flat(32), 3, R(longlived, guard), true);
        const bool accepted = handle_of(a) == handle_of(r);
        const size_t before = pool.get_non_padded_pool_size();
        pool.release_memory(z.get(), 2, "n2", 0);   // the later tenant leaves (re-allocation after a shape change)
        const size_t after = pool.get_non_padded_pool_size();
        const bool still_held = handle_of(a) == handle_of(r);
        // a new short request overlapping long cannot use the block, a new one disjoint from early and long can
        const auto t2 = req(4, 0, 30, 32);
        auto s2 = get(pool, flat(48), 4, R(t2, guard), true);
        const auto t3 = req(5, 0, 95, 99);
        auto s3 = get(pool, flat(32), 5, R(t3, guard), true);
        std::cout << "[P10e] guard=" << guard << " accepted=" << accepted << " blocks before/after release " << before << "/" << after
                  << " after t2,t3 " << pool.get_non_padded_pool_size() << " t3 in block " << (handle_of(s3) == handle_of(a)) << std::endl;
        return std::make_tuple(accepted, before, after, still_held, pool.get_non_padded_pool_size(), handle_of(s2) == handle_of(a));
    };
    const auto off = run(false);
    const auto on = run(true);
    EXPECT_TRUE(std::get<0>(on)) << "accepted into the block because of the later tenant";
    EXPECT_TRUE(std::get<3>(on)) << "the request still holds the block after the later tenant left";
    EXPECT_EQ(std::get<2>(on), 1u) << "block stays alive for early and long";
    EXPECT_EQ(on, off) << "pool total and placement equal guard off at every step: the exemption only loses its benefit, no correctness effect";
}

// C-3 graph level multi-round variant: not constructed. A dynamic graph in which the later tenant of an oversized block shrinks / changes block in a
// later round while the guarded request stays needs the guard-accepted placement to be observable per round through the public API (the pool keeps no
// per-block user list API) and a deterministic pool order across allocations of several dynamic nodes; P10e covers the same transition at the pool level.
TEST(pool_pinning_guard_graph_level, later_tenant_leaves_in_a_later_round_UNCOVERED) {
    GTEST_SKIP() << "uncovered: graph level multi-round later-tenant departure (see comment); pool level P10e covers the transition";
}

// ===================================================================================================================================
// graph level
// ===================================================================================================================================
//   G1  unified_active(p): mode x queue
//   G2  C11 flip: the mixed class (static holder + dynamic reader) keeps the bit outside unified_active only
//   G3  Pattern A (N siblings): outputs equal the enable_memory_pool=false reference, pool bytes legacy vs unified are reported
//   G4  Pattern B (in-place concat holder + sum): outputs equal the reference, nothing promoted behind an invalid interval
//   G5  Pattern C (oneDNN sum residual chain): outputs equal the reference (SKIP without oneDNN)
//   G6  dynamic multi round (grow / shrink / grow): outputs equal the reference, no ghost users, pool bytes legacy vs unified
//   G7  C-P2-1: the producer of an output view has death_inf in its pool request
//   G8  requests: internal buffers use [pos, pos], class root is the storage class root
//   N20 unified blob imported on an out-of-order queue throws; the compile-time mode wins on import
namespace {

layout f32l(const ov::PartialShape& s) {
    return layout{s, data_types::f32, format::bfyx};
}

ExecutionConfig cfg_for(engine& eng, MemoryOptMode mode, bool pool = true, QueueTypes q = QueueTypes::in_order) {
    ExecutionConfig config = get_test_default_config(eng);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::queue_type(q));
    config.set_property(ov::intel_gpu::memory_optimization_mode(mode));
    config.set_property(ov::intel_gpu::enable_memory_pool(pool));
    if (q != QueueTypes::in_order) {
        config.set_property(ov::intel_gpu::use_onednn(false));
    }
    return config;
}

struct run_result {
    std::vector<std::map<std::string, std::vector<float>>> outs;   // per round
    uint64_t pool_bytes = 0;
    size_t pool_blocks = 0;
    size_t ghost_users = 0;     // pool users that are not primitives of the network (should stay 0)
    bool unified_active = false;
};

using topo_fn = std::function<topology(engine&)>;
using feed_fn = std::function<void(engine&, network&, int)>;

run_result run_net(engine& eng, const topo_fn& make, const feed_fn& feed, int rounds, MemoryOptMode mode, bool pool = true) {
    run_result r;
    auto net = network::build_network(eng, make(eng), cfg_for(eng, mode, pool));
    if (const auto* sg = net->get_program()->get_storage_graph()) {
        r.unified_active = sg->unified_active();
    }
    for (int round = 0; round < rounds; ++round) {
        feed(eng, *net, round);
        std::map<std::string, std::vector<float>> res;
        for (auto& o : net->execute()) {
            auto mem = o.second.get_memory();
            mem_lock<float, mem_lock_type::read> lock(mem, get_test_stream());
            res[o.first] = std::vector<float>(lock.begin(), lock.end());
        }
        r.outs.push_back(std::move(res));
    }
    r.pool_blocks = net->get_memory_pool().get_non_padded_pool_size();
#ifdef GPU_DEBUG_CONFIG
    for (const auto& b : net->get_memory_pool().get_pool_blocks(net->get_id())) {
        r.pool_bytes += b.bytes;
    }
    std::set<size_t> uids;
    for (const auto* n : net->get_program()->get_processing_order()) {
        uids.insert(n->get_unique_id());
    }
    for (auto uid : net->get_memory_pool().get_all_user_uids(net->get_id())) {
        r.ghost_users += uids.count(uid) ? 0 : 1;
    }
#endif
    return r;
}

void expect_same_outputs(const run_result& a, const run_result& b, const std::string& what) {
    ASSERT_EQ(a.outs.size(), b.outs.size()) << what;
    for (size_t round = 0; round < a.outs.size(); ++round) {
        ASSERT_EQ(a.outs[round].size(), b.outs[round].size()) << what << " round " << round;
        for (const auto& [name, va] : a.outs[round]) {
            const auto it = b.outs[round].find(name);
            ASSERT_TRUE(it != b.outs[round].end()) << what << " output " << name;
            ASSERT_EQ(va.size(), it->second.size()) << what << " " << name << " round " << round;
            for (size_t i = 0; i < va.size(); ++i) {
                ASSERT_EQ(va[i], it->second[i]) << what << " " << name << " round " << round << " @" << i;
            }
        }
    }
}

memory::ptr patterned(engine& eng, const layout& l, int seed) {
    auto m = eng.allocate_memory(l);
    std::vector<float> v(m->count());
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<float>((static_cast<int>(i) * 7 + seed * 13) % 17) - 8.f;
    }
    set_values(m, v);
    return m;
}

void report(const std::string& name, const run_result& leg, const run_result& uni) {
    std::cout << "[ UIA-4 ] " << name << ": legacy pool bytes " << leg.pool_bytes << " blocks " << leg.pool_blocks << " | unified pool bytes " << uni.pool_bytes
              << " blocks " << uni.pool_blocks << " (unified_active=" << uni.unified_active << ")" << std::endl;
}

// Pattern A: N sibling branches that share the upstream P and are structurally unreachable from each other
topology pattern_a(engine&, int n = 4) {
    topology t;
    t.add(input_layout("in", f32l({16, 32})));
    t.add(activation("P", input_info("in"), activation_func::relu));
    for (int k = 0; k < n; ++k) {
        t.add(activation("X" + std::to_string(k), input_info("P"), activation_func::relu));
        t.add(activation("Y" + std::to_string(k), input_info("X" + std::to_string(k)), activation_func::abs));
    }
    std::string acc = "Y0";
    for (int k = 1; k < n; ++k) {
        const std::string j = "J" + std::to_string(k);
        t.add(eltwise(j, {input_info(acc), input_info("Y" + std::to_string(k))}, eltwise_mode::sum));
        acc = j;
    }
    t.add(activation("O", input_info(acc), activation_func::abs));
    return t;
}

void feed_a(engine& e, network& n, int r) {
    n.set_input_data("in", patterned(e, f32l({16, 32}), r + 1));
}

memory::ptr const_mem_f16(engine& eng, size_t f, float v) {
    auto m = eng.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(f), 32, 32}, data_types::f16, format::bfyx});
    set_values(m, std::vector<ov::float16>(m->count(), ov::float16(v)));
    return m;
}

// Pattern B: in-place concat holder followed by a sum with a constant
topology pattern_b(engine& eng) {
    const auto l = f32l({1, 16, 32, 32});
    topology t;
    t.add(input_layout("in1", l));
    t.add(input_layout("in2", l));
    t.add(reorder("P1", input_info("in1"), format::bfyx, data_types::f16));
    t.add(reorder("P2", input_info("in2"), format::bfyx, data_types::f16));
    t.add(concatenation("C", {input_info("P1"), input_info("P2")}, 1));
    t.add(activation("A", input_info("C"), activation_func::relu));
    t.add(cldnn::data("kb", const_mem_f16(eng, 32, 1.f)));
    t.add(eltwise("B", {input_info("A"), input_info("kb")}, eltwise_mode::sum));
    t.add(reorder("out", input_info("B"), format::bfyx, data_types::f32));
    return t;
}

void feed_b(engine& e, network& n, int r) {
    const auto l = f32l({1, 16, 32, 32});
    n.set_input_data("in1", patterned(e, l, r + 1));
    n.set_input_data("in2", patterned(e, l, r + 5));
}

// Pattern C: oneDNN sum residual chain, in -> x_proj -> fc_1..fc_k -> p ; res = p + x_proj ; out = softmax(res)
topology pattern_c(engine& eng, int k = 3) {
    auto fc = [&](topology& t, const std::string& id, const std::string& in) {
        auto w = eng.allocate_memory(layout{ov::PartialShape{64, 64}, data_types::f32, format::bfyx});
        set_values(w, std::vector<float>(w->count(), 0.01f));
        t.add(cldnn::data(id + "_w", w));
        t.add(fully_connected(id, input_info(in), id + "_w"));
    };
    topology t;
    t.add(input_layout("in", f32l({32, 64})));
    fc(t, "x_proj", "in");
    std::string cur = "x_proj";
    for (int i = 1; i <= k; ++i) {
        const std::string id = "fc_" + std::to_string(i);
        fc(t, id, cur);
        cur = id;
    }
    fc(t, "p", cur);
    t.add(eltwise("res", input_info("p"), input_info("x_proj"), eltwise_mode::sum));
    t.add(softmax("out", input_info("res"), 1));
    return t;
}

void feed_c(engine& e, network& n, int r) {
    n.set_input_data("in", patterned(e, f32l({32, 64}), r + 1));
}

// dynamic: batch changes every round; two sibling branches and a join
topology dynamic_a(engine&) {
    topology t;
    t.add(input_layout("in", f32l({-1, 32})));
    t.add(activation("P", input_info("in"), activation_func::relu));
    t.add(activation("X0", input_info("P"), activation_func::relu));
    t.add(activation("Y0", input_info("X0"), activation_func::abs));
    t.add(activation("X1", input_info("P"), activation_func::abs));
    t.add(activation("Y1", input_info("X1"), activation_func::relu));
    t.add(eltwise("J", {input_info("Y0"), input_info("Y1")}, eltwise_mode::sum));
    t.add(activation("O", input_info("J"), activation_func::abs));
    return t;
}
const std::vector<int> kBatches = {4, 16, 8, 2, 16, 1, 12};
void feed_dyn(engine& e, network& n, int r) {
    n.set_input_data("in", patterned(e, f32l({kBatches[static_cast<size_t>(r) % kBatches.size()], 32}), r + 1));
}

}  // namespace

TEST(unified_inplace_uia4, G1_unified_active_follows_mode_and_queue) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto active_of = [&](MemoryOptMode mode, QueueTypes q) {
        auto net = network::build_network(eng, pattern_a(eng), cfg_for(eng, mode, true, q));
        const auto* sg = net->get_program()->get_storage_graph();
        return std::make_pair(sg != nullptr && sg->unified_active(), net->get_stream().get_queue_type());
    };
    EXPECT_FALSE(active_of(MemoryOptMode::legacy, QueueTypes::in_order).first);
    EXPECT_TRUE(active_of(MemoryOptMode::unified_pool, QueueTypes::in_order).first);
    // program level only: no stream is needed to evaluate the predicate
    auto prog = program::build_program(eng, pattern_a(eng), cfg_for(eng, MemoryOptMode::unified_pool, true, QueueTypes::out_of_order));
    const auto* sg = prog->get_storage_graph();
    ASSERT_NE(sg, nullptr);
    if (prog->get_config().get_queue_type() != QueueTypes::out_of_order) {
        GTEST_SKIP() << "the out-of-order queue was overridden by the configuration (uncovered)";
    }
    EXPECT_FALSE(sg->unified_active()) << "OOOQ: the interval pool is never authoritative";
}

TEST(unified_inplace_uia4, G2_mixed_class_bit_follows_unified_active) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto make = [&] {
        topology t;
        const auto l = f32l({1, 16, 32, 32});
        t.add(input_layout("in1", l));
        t.add(input_layout("in2", l));
        t.add(activation("P1", input_info("in1"), activation_func::relu));
        t.add(activation("P2", input_info("in2"), activation_func::abs));
        t.add(concatenation("C", {input_info("P1"), input_info("P2")}, 1));
        t.add(input_layout("din", f32l({-1, 32, 32, 32})));
        t.add(eltwise("R", {input_info("C"), input_info("din")}, eltwise_mode::sum));
        return t;
    };
    for (auto mode : {MemoryOptMode::legacy, MemoryOptMode::unified_pool}) {
        SCOPED_TRACE(mode == MemoryOptMode::legacy ? "legacy" : "unified_pool");
        auto prog = program::build_program(eng, make(), cfg_for(eng, mode));
        const auto* sg = prog->get_storage_graph();
        ASSERT_NE(sg, nullptr);
        if (!prog->get_node("C").can_be_optimized()) {
            GTEST_SKIP() << "the concat did not become in-place in this pipeline (uncovered)";
        }
        const auto* c = sg->class_of(prog->get_node("C"), 0);
        ASSERT_NE(c, nullptr);
        const bool bit = (c->fallback & fb_needs_interval_protection) != 0;
        EXPECT_EQ(bit, mode == MemoryOptMode::legacy) << "C11: the bit stays outside unified_active and is gone inside";
        EXPECT_EQ(sg->unified_active(), mode == MemoryOptMode::unified_pool);
    }
}

TEST(unified_inplace_uia4, G3_pattern_a_siblings_outputs_equal_reference_and_pool_bytes_are_reported) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto ref = run_net(eng, [](engine& e) { return pattern_a(e); }, feed_a, 3, MemoryOptMode::legacy, /*pool=*/false);
    auto leg = run_net(eng, [](engine& e) { return pattern_a(e); }, feed_a, 3, MemoryOptMode::legacy);
    auto uni = run_net(eng, [](engine& e) { return pattern_a(e); }, feed_a, 3, MemoryOptMode::unified_pool);
    ASSERT_TRUE(uni.unified_active);
    expect_same_outputs(ref, leg, "legacy vs no-pool");
    expect_same_outputs(ref, uni, "unified vs no-pool");
    report("G3 pattern A N=4", leg, uni);
    EXPECT_EQ(uni.ghost_users, 0u);
#ifdef GPU_DEBUG_CONFIG
    EXPECT_LE(uni.pool_bytes, leg.pool_bytes) << "siblings with disjoint lifetimes must not need more pool bytes than the oooq closure";
#endif
}

TEST(unified_inplace_uia4, G3b_pattern_a_oracle_every_shared_block_has_disjoint_intervals) {
    // Simulated execution oracle: for every pair of nodes that share one block in the unified network, the lifetimes on the execution axis
    // (position .. last reader position) are disjoint. Reads only the program and the network, not the pool intervals.
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto net = network::build_network(eng, pattern_a(eng, 6), cfg_for(eng, MemoryOptMode::unified_pool));
    feed_a(eng, *net, 0);
    net->execute();
    const auto& prog = *net->get_program();
    const auto axis = exec_axis::build(prog);
    ASSERT_TRUE(axis.valid());
    struct life { const program_node* n; uint32_t lo, hi; const void* h; };
    std::vector<life> lives;
    for (const auto* n : prog.get_processing_order()) {
        const auto pos = axis.position(*n);
        if (!pos || n->is_output() || n->is_type<input_layout>()) {
            continue;
        }
        const auto inst = net->get_primitive(n->id());
        if (!inst->outputs_allocated() || inst->output_memory_ptr() == nullptr) {
            continue;
        }
        uint32_t hi = *pos;
        for (const auto* u : n->get_users()) {
            if (const auto up = axis.position(*u)) {
                hi = std::max(hi, *up);
            }
        }
        lives.push_back({n, *pos, hi, inst->output_memory_ptr()->get_internal_params().mem});
    }
    size_t shared_pairs = 0;
    for (size_t i = 0; i < lives.size(); ++i) {
        for (size_t j = i + 1; j < lives.size(); ++j) {
            if (lives[i].h != lives[j].h) {
                continue;
            }
            ++shared_pairs;
            const bool disjoint = lives[i].hi < lives[j].lo || lives[j].hi < lives[i].lo;
            EXPECT_TRUE(disjoint) << lives[i].n->id() << " [" << lives[i].lo << "," << lives[i].hi << "] and " << lives[j].n->id() << " [" << lives[j].lo << ","
                                  << lives[j].hi << "] share a block";
        }
    }
    std::cout << "[ UIA-4 ] G3b oracle: " << lives.size() << " pooled tensors, " << shared_pairs << " sharing pairs, all disjoint" << std::endl;
    EXPECT_GT(shared_pairs, 0u) << "the siblings must share blocks (otherwise the oracle checks nothing)";
}

TEST(unified_inplace_uia4, G4_pattern_b_concat_holder_outputs_equal_reference) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto ref = run_net(eng, [](engine& e) { return pattern_b(e); }, feed_b, 3, MemoryOptMode::legacy, false);
    auto leg = run_net(eng, [](engine& e) { return pattern_b(e); }, feed_b, 3, MemoryOptMode::legacy);
    auto uni = run_net(eng, [](engine& e) { return pattern_b(e); }, feed_b, 3, MemoryOptMode::unified_pool);
    ASSERT_TRUE(uni.unified_active);
    expect_same_outputs(ref, leg, "legacy vs no-pool");
    expect_same_outputs(ref, uni, "unified vs no-pool");
    report("G4 pattern B concat holder", leg, uni);
    EXPECT_EQ(uni.ghost_users, 0u);
}

TEST(unified_inplace_uia4, G5_pattern_c_onednn_sum_chain_outputs_equal_reference) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    if (!eng.get_device_info().supports_immad) {
        GTEST_SKIP() << "oneDNN sum post-op requires supports_immad (uncovered)";
    }
    auto probe = program::build_program(eng, pattern_c(eng), cfg_for(eng, MemoryOptMode::unified_pool));
    bool has_sum = false;
#ifdef ENABLE_ONEDNN_FOR_GPU
    for (const auto& d : probe->get_node("p").get_fused_primitives_onednn()) {
        has_sum = has_sum || d.op_type == onednn_post_op_type::sum;
    }
#endif
    if (!has_sum) {
        GTEST_SKIP() << "the oneDNN sum did not form on this device (uncovered)";
    }
    auto ref = run_net(eng, [](engine& e) { return pattern_c(e); }, feed_c, 3, MemoryOptMode::legacy, false);
    auto leg = run_net(eng, [](engine& e) { return pattern_c(e); }, feed_c, 3, MemoryOptMode::legacy);
    auto uni = run_net(eng, [](engine& e) { return pattern_c(e); }, feed_c, 3, MemoryOptMode::unified_pool);
    ASSERT_TRUE(uni.unified_active);
    expect_same_outputs(ref, leg, "legacy vs no-pool");
    expect_same_outputs(ref, uni, "unified vs no-pool");
    report("G5 pattern C oneDNN sum", leg, uni);
    EXPECT_EQ(uni.ghost_users, 0u);
}

TEST(unified_inplace_uia4, G6_dynamic_multi_round_outputs_equal_reference_without_ghost_users) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    const int rounds = static_cast<int>(kBatches.size());
    auto ref = run_net(eng, [](engine& e) { return dynamic_a(e); }, feed_dyn, rounds, MemoryOptMode::legacy, false);
    auto leg = run_net(eng, [](engine& e) { return dynamic_a(e); }, feed_dyn, rounds, MemoryOptMode::legacy);
    auto uni = run_net(eng, [](engine& e) { return dynamic_a(e); }, feed_dyn, rounds, MemoryOptMode::unified_pool);
    ASSERT_TRUE(uni.unified_active);
    expect_same_outputs(ref, leg, "legacy vs no-pool");
    expect_same_outputs(ref, uni, "unified vs no-pool");
    report("G6 dynamic siblings (7 rounds)", leg, uni);
    EXPECT_EQ(uni.ghost_users, 0u);
}

TEST(unified_inplace_uia4, G7_cp21_producer_of_an_output_view_dies_at_infinity) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("in", f32l({4, 8})));
    t.add(activation("P", input_info("in"), activation_func::relu));
    t.add(reorder("OUTV", input_info("P"), format::bfyx, data_types::f32));
    t.add(activation("B1", input_info("P"), activation_func::abs));
    t.add(activation("B2", input_info("B1"), activation_func::abs));
    auto cfg = cfg_for(eng, MemoryOptMode::unified_pool);
    cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"OUTV", "B2"}));
    auto prog = program::build_program(eng, t, cfg, false, /*no_optimizations=*/true, false);
    for (auto* n : prog->get_processing_order()) {
        n->get_output_layouts(false);
        n->set_unique_id();
    }
    auto& po = prog->get_processing_order();
    const std::vector<primitive_id> order = {"in", "P", "OUTV", "B1", "B2"};
    for (size_t i = order.size() - 1; i-- > 0;) {
        auto& node = prog->get_node(order[i]);
        auto& next = prog->get_node(order[i + 1]);
        po.erase(&node);
        po.insert(&next, &node);
    }
    prog->get_node("OUTV").can_be_optimized(true);
    {
        port_binding_spec spec;   // OUTV is a view of dep 0 (the Result reorder of the unified design)
        spec.certainty = binding_certainty::must_alias;
        spec.relation = alias_relation::view;
        spec.anchor = provider_anchor::input_dep;
        spec.edge_idx = 0;
        prog->get_node("OUTV").set_port_binding(0, spec);
    }
    const auto axis = exec_axis::build(*prog);
    ASSERT_TRUE(axis.valid());
    const auto mag = mutable_alias_graph::build(*prog);
    const auto sg = storage_graph::build(*prog, mag, axis);
    ASSERT_TRUE(sg.unified_active());
    const auto rp = sg.make_output_request(prog->get_node("P"), 0);
    if (const auto* kp = sg.class_of(prog->get_node("P"), 0)) {
        std::cout << "[ UIA-4 ] G7 class of P: members " << kp->members.size() << " domain " << kp->domain << " fallback " << kp->fallback << " iv ["
                  << kp->class_iv.birth << "," << kp->class_iv.death << "] inf " << kp->class_iv.death_inf << " valid " << kp->class_iv.valid << std::endl;
    }
    EXPECT_TRUE(rp.interval.valid);
    EXPECT_TRUE(rp.interval.death_inf) << "the class of P contains the network output view OUTV: it must never die";
    const auto rb = sg.make_output_request(prog->get_node("B1"), 0);
    EXPECT_TRUE(rb.interval.valid);
    EXPECT_FALSE(rb.interval.death_inf);
    EXPECT_TRUE(rp.interval.overlaps(rb.interval)) << "B1 runs after OUTV and must conflict with the producer block";
}

TEST(unified_inplace_uia4, G8_requests_for_internal_buffers_and_class_roots) {
    auto& eng = get_test_engine();
    auto prog = program::build_program(eng, pattern_a(eng, 3), cfg_for(eng, MemoryOptMode::unified_pool));
    const auto* sg = prog->get_storage_graph();
    ASSERT_NE(sg, nullptr);
    ASSERT_TRUE(sg->unified_active());
    const auto axis = exec_axis::build(*prog);
    const auto& x1 = prog->get_node("X1");
    const auto ri = sg->make_internal_request(x1, 2);
    ASSERT_TRUE(ri.interval.valid);
    EXPECT_EQ(ri.interval.birth, *axis.position(x1));
    EXPECT_EQ(ri.interval.death, *axis.position(x1)) << "an internal buffer lives exactly inside the execution of its node";
    EXPECT_EQ(ri.tkey.space(), tensor_space::internal_buf);
    EXPECT_EQ(ri.tkey.port(), 2u);
    EXPECT_FALSE(ri.class_root.valid());
    const auto ro = sg->make_output_request(x1, 0);
    ASSERT_TRUE(ro.interval.valid);
    EXPECT_TRUE(ro.class_root.valid());
    EXPECT_EQ(ro.class_root, sg->class_of(x1, 0)->root);
    EXPECT_EQ(ro.total_exec_len, axis.size());
    // a node outside the graph / without a class: an invalid interval (fail closed)
    EXPECT_FALSE(sg->make_output_request(x1, 7).interval.valid);
}

namespace {
std::shared_ptr<ov::Model> relu_model() {
    auto p = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 4});
    auto r = std::make_shared<ov::op::v0::Relu>(p);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(r)}, ov::ParameterVector{p});
}
}  // namespace

namespace {
#ifdef _WIN32
inline int setenv(const char* name, const char* value, int) {
    return _putenv_s(name, value);
}
inline int unsetenv(const char* name) {
    return _putenv_s(name, "");
}
#endif

// release-internal options are reachable through the environment only (OV_GPU_<NAME>); restored on scope exit
struct env_guard {
    std::vector<std::pair<std::string, std::string>> saved;
    void set(const std::string& k, const char* v) {
        const char* old = std::getenv(k.c_str());
        saved.emplace_back(k, old ? old : "\x01unset");
        if (v) {
            setenv(k.c_str(), v, 1);
        } else {
            unsetenv(k.c_str());
        }
    }
    ~env_guard() {
        for (auto& [k, v] : saved) {
            if (v == "\x01unset") {
                unsetenv(k.c_str());
            } else {
                setenv(k.c_str(), v.c_str(), 1);
            }
        }
    }
};
}  // namespace

TEST(unified_inplace_uia4, N20_unified_blob_ooo_import_throws_and_legacy_blob_does_not) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    ov::Core core;
    auto export_blob = [&](const char* mode) {
        env_guard env;
        env.set("OV_GPU_MEMORY_OPTIMIZATION_MODE", mode);
        env.set("OV_GPU_QUEUE_TYPE", "in-order");
        env.set("OV_GPU_USE_ONEDNN", "0");
        auto compiled = core.compile_model(relu_model(), "GPU");
        std::stringstream ss;
        compiled.export_model(ss);
        return ss.str();
    };
    // import-time environment: queue type (and optionally another mode) as the "import call" overrides
    auto import_blob = [&](const std::string& blob, const char* queue, const char* mode) {
        env_guard env;
        env.set("OV_GPU_QUEUE_TYPE", queue);
        env.set("OV_GPU_USE_ONEDNN", "0");
        env.set("OV_GPU_MEMORY_OPTIMIZATION_MODE", mode);
        std::stringstream in(blob);
        auto imported = core.import_model(in, "GPU");
        auto req = imported.create_infer_request();
        ov::Tensor t(ov::element::f32, ov::Shape{2, 4});
        const float v[8] = {-1.f, 2.f, -3.f, 4.f, -5.f, 6.f, -7.f, 8.f};
        std::memcpy(t.data(), v, sizeof(v));
        req.set_input_tensor(t);
        req.infer();
        auto o = req.get_output_tensor(0);
        for (size_t i = 0; i < 8; ++i) {
            EXPECT_EQ(o.data<float>()[i], std::max(v[i], 0.f));
        }
    };
    const auto unified_blob = export_blob("unified_pool");
    const auto legacy_blob = export_blob("legacy");
    EXPECT_NO_THROW(import_blob(unified_blob, "in-order", "unified_pool"));
    EXPECT_NO_THROW(import_blob(legacy_blob, "in-order", "legacy"));
    // out-of-order import of a unified blob must throw (N-20); of a legacy blob must not
    EXPECT_ANY_THROW(import_blob(unified_blob, "out-of-order", "unified_pool"));
    EXPECT_NO_THROW(import_blob(legacy_blob, "out-of-order", "legacy"));
}

// I-U8 exemption (a): a dynamic output buffer of exactly output_reclaim_min_size bytes is reclaimed when the shape shrinks by more than 10x
// (HEAD kept it because of "<=").
TEST(unified_inplace_uia4, R1_reclaim_boundary_is_strictly_below_min_size) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    const size_t big_bytes = 80 * 32 * sizeof(float);
    auto cfg = cfg_for(eng, MemoryOptMode::legacy);
    cfg.set_property(ov::intel_gpu::output_reclaim_min_size(big_bytes));
    topology t;
    t.add(input_layout("in", f32l({-1, 32})));
    t.add(activation("A", input_info("in"), activation_func::relu));
    t.add(activation("B", input_info("A"), activation_func::abs));
    auto net = network::build_network(eng, t, cfg);
    auto held = [&] {
        return net->get_primitive("A")->output_memory_ptr()->get_mem_tracker()->size();
    };
    net->set_input_data("in", patterned(eng, f32l({80, 32}), 1));
    net->execute();
    EXPECT_EQ(held(), big_bytes);
    net->set_input_data("in", patterned(eng, f32l({4, 32}), 2));
    auto out = net->execute();
    EXPECT_LT(held(), big_bytes) << "shrunk by 20x with max_output_bytes == reclaim_min_size: the buffer must be reclaimed";
    mem_lock<float, mem_lock_type::read> lock(out.at("B").get_memory(), get_test_stream());
    EXPECT_EQ(lock.size(), 4u * 32u);
}
