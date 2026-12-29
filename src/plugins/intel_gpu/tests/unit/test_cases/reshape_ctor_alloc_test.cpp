// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// A static reshape that is not optimized out allocated its output twice at construction: once in the primitive_inst constructor and once more in
// the reshape constructor (while the first buffer was still alive), so the construction-time peak was one output block above the footprint.

#include "test_utils.h"

#include <iostream>
#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "program_node.h"

using namespace cldnn;
using namespace ::tests;

namespace {
uint64_t used_device_total(engine& e) {
    uint64_t s = 0;
    for (auto t : {allocation_type::cl_mem, allocation_type::usm_host, allocation_type::usm_shared, allocation_type::usm_device}) {
        s += e.get_used_device_memory(t);
    }
    return s;
}
}  // namespace

TEST(reshape_ctor_alloc, non_optimized_static_reshape_allocates_output_once) {
    auto eng = create_test_engine();
    const layout in_l{ov::PartialShape{1, 16, 1024, 1024}, data_types::f32, format::bfyx};
    const uint64_t out_bytes = in_l.bytes_count();
    topology t;
    t.add(input_layout("in", in_l));
    t.add(activation("prod", input_info("in"), activation_func::relu));
    // `rs` is a network output, so it is not optimized out and has to own its buffer
    t.add(reshape("rs", input_info("prod"), false, std::vector<int64_t>{1, 16, 256, 4096}, ov::PartialShape{1, 16, 256, 4096}));

    ExecutionConfig cfg = get_test_default_config(*eng);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto prog = program::build_program(*eng, t, cfg, false, false);
    ASSERT_FALSE(prog->get_node("rs").can_be_optimized());
    const auto cur0 = used_device_total(*eng);
    network net(prog, 0);
    const auto cur1 = used_device_total(*eng);
    const auto peak = eng->get_max_used_device_memory();
    std::cout << "[reshape_ctor_alloc] cur0=" << cur0 << " cur1=" << cur1 << " peak=" << peak << " out_bytes=" << out_bytes << std::endl;
    ASSERT_GE(cur1, cur0 + out_bytes) << "the reshape output must be allocated at construction";
    EXPECT_LT(peak - cur1, out_bytes) << "construction peak exceeds the footprint by a whole output block: the reshape output was allocated twice";
}
