// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// a oneDNN eltwise sum accumulated into a view whose owner has another reader. The sum is downgraded to a binary_add by
// resolve_inplace_conflicts (memory_optimization_mode=unified_pool); the legacy mode keeps the in-place sum (and is wrong for a late reader).

#include "test_utils.h"
#include "random_generator.hpp"

#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/crop.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/permute.hpp"
#include "intel_gpu/primitives/strided_slice.hpp"
#include "intel_gpu/primitives/convolution.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/primitives/resample.hpp"
#include "openvino/op/interpolate.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/assign.hpp"
#include "intel_gpu/primitives/read_value.hpp"

#include "program_node.h"
#include "program_helpers.h"
#include "primitive_inst.h"
#include "alias_validation.h"
#include "exec_axis.h"
#include "intel_gpu/runtime/internal_properties.hpp"

#include <iostream>
#include <sstream>

using namespace cldnn;
using namespace ::tests;

namespace {

std::string node_flags(const program& prog, const primitive_id& id) {
    std::ostringstream os;
    if (!prog.has_node(id)) {
        os << id << ": <not in program (removed)>";
        return os.str();
    }
    auto& n = prog.get_node(id);
    os << id << ": can_be_optimized=" << n.can_be_optimized() << " runtime_skippable=" << n.is_runtime_skippable()
       << " can_share_buffer=" << n.can_share_buffer() << " is_output=" << n.is_output()
       << " fmt=" << n.get_output_layout().format.to_string();
    return os.str();
}

void dump_flags(const program& prog, const std::vector<primitive_id>& ids) {
    for (auto& id : ids)
        std::cout << "[FLAGS] " << node_flags(prog, id) << std::endl;
}

std::vector<float> read_f32(const network_output& o, stream& s) {
    auto mem = o.get_memory();
    cldnn::mem_lock<float> p(mem, s);
    return std::vector<float>(p.begin(), p.end());
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Row 11: oneDNN eltwise-sum accumulated into a view whose owner has another reader.
//   conv1(in1) = X ; V = reshape(X) ; R = relu(X) (other reader of X's ORIGINAL data)
//   conv3(conv2b(conv2(in2))) with eltwise sum fused, sum-input V.
// ---------------------------------------------------------------------------------------------
// The oneDNN sum into a view whose owner has another reader.
// The construction is probed first with the resolution switch OFF: the sum must really have formed at the end of the pipeline (frozen entry is
// a sum, live predicate says sum, the view is cbo), otherwise GTEST_SKIP. Reader order is not forced by data in the non-late variants, so the
// expectation is computed from exec_axis: the sum must be downgraded iff some reader of the owner class runs after the writer.
// switch_off: the same graph with the switch off must give wrong data for a late reader (otherwise the test proves nothing).
static void expect_close_f32(const std::map<std::string, network_output>& outs, const std::map<std::string, network_output>& outs_ref,
                             const std::string& id, stream& stream, size_t* bad_out = nullptr) {
    const auto got = read_f32(outs.at(id), stream);
    const auto ref = read_f32(outs_ref.at(id), stream);
    ASSERT_EQ(got.size(), ref.size()) << id;
    size_t bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::abs(got[i] - ref[i]) > 2e-2f + 0.05f * std::abs(ref[i])) {
            ++bad;
        }
    }
    if (bad_out != nullptr) {
        *bad_out += bad;
    } else {
        EXPECT_EQ(bad, 0u) << id << ": " << bad << " of " << got.size() << " elements differ beyond the fp16 tolerance";
    }
}

static void run_sum_into_view(format conv_fmt, bool use_resample_view = false, bool late_reader = false, bool switch_off = false) {
    auto& engine = get_test_engine();
    auto& stream = get_test_stream();
    if (!engine.get_device_info().supports_immad) {
        std::cout << "[FLAGS] supports_immad=0 -> NOT RUN" << std::endl;
        GTEST_SKIP() << "oneDNN (immad) not available on this device";
    }
    layout l1{ov::PartialShape{1, 16, 32, 32}, data_types::f16, format::bfyx};
    layout l2{use_resample_view ? ov::PartialShape{1, 16, 32, 32} : ov::PartialShape{1, 16, 64, 16}, data_types::f16, format::bfyx};
    layout lw{ov::PartialShape{16, 16, 1, 1}, data_types::f16, format::bfyx};
    auto w = engine.allocate_memory(lw);
    {
        std::vector<ov::float16> wv(256);
        for (size_t o = 0; o < 16; o++)
            for (size_t i = 0; i < 16; i++)
                wv[o * 16 + i] = ov::float16((o == i) ? 0.5f : (((o + 2 * i) % 5 == 0) ? 0.125f : 0.f));
        set_values(w, wv);
    }
    auto in1 = engine.allocate_memory(l1), in2 = engine.allocate_memory(l2);
    {
        std::vector<ov::float16> v1(l1.count()), v2(l2.count());
        for (size_t i = 0; i < v1.size(); i++) v1[i] = ov::float16(static_cast<float>(i % 17) * 0.125f - 1.0f);
        for (size_t i = 0; i < v2.size(); i++) v2[i] = ov::float16(static_cast<float>((i * 3) % 13) * 0.0625f - 0.5f);
        set_values(in1, v1); set_values(in2, v2);
    }

    auto add_topo = [&](topology& t) {
        t.add(input_layout("in1", l1)); t.add(input_layout("in2", l2));
        t.add(data("w", w));
        t.add(convolution("conv1", input_info("in1"), "w", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
        if (use_resample_view)
            t.add(resample("view", input_info("conv1"), tensor(1, 16, 32, 32), 1, ov::op::v4::Interpolate::InterpolateMode::NEAREST));
        else
            t.add(reshape("view", input_info("conv1"), false, std::vector<int64_t>{1, 16, 64, 16}, ov::PartialShape{1, 16, 64, 16}));
        t.add(activation("reader", input_info("conv1"), activation_func::abs));
        t.add(reorder("out_reader", input_info("reader"), format::bfyx, data_types::f32));
        t.add(convolution("conv2", input_info("in2"), "w", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
        t.add(convolution("conv2b", input_info("conv2"), "w", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
        t.add(convolution("conv3", input_info("conv2b"), "w", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
        t.add(eltwise("sum", input_info("conv3"), input_info("view"), eltwise_mode::sum));
        t.add(reorder("out_sum", input_info("sum"), format::bfyx, data_types::f32));
        if (late_reader) {
            // reads X (conv1) AFTER the sum result exists: topologically forced to run after conv3
            if (use_resample_view) {
                t.add(eltwise("late", input_info("conv1"), input_info("sum"), eltwise_mode::prod));
            } else {
                t.add(reshape("sum_back", input_info("sum"), false, std::vector<int64_t>{1, 16, 32, 32}, ov::PartialShape{1, 16, 32, 32}));
                t.add(eltwise("late", input_info("conv1"), input_info("sum_back"), eltwise_mode::prod));
            }
            t.add(reorder("out_late", input_info("late"), format::bfyx, data_types::f32));
        }
    };
    topology test_t, ref_t;
    add_topo(test_t); add_topo(ref_t);

    ov::intel_gpu::ImplementationDesc od = {conv_fmt, "", impl_types::onednn};
    auto make_config = [&](bool resolution_on) {
        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        ov::intel_gpu::ImplForcingMap forced{{"conv1", od}, {"conv2", od}, {"conv2b", od}, {"conv3", od}};
        if (use_resample_view)
            forced.emplace("view", ov::intel_gpu::ImplementationDesc{conv_fmt, "", impl_types::ocl});
        config.set_property(ov::intel_gpu::force_implementations(forced));
        config.set_property(ov::intel_gpu::memory_optimization_mode(resolution_on ? ov::intel_gpu::MemoryOptMode::unified_pool
                                                                                              : ov::intel_gpu::MemoryOptMode::legacy));
        return config;
    };
    ExecutionConfig config_ref = get_test_default_config(engine);
    config_ref.set_property(ov::intel_gpu::optimize_data(false));

    network net_ref(engine, ref_t, config_ref);
    net_ref.set_input_data("in1", in1); net_ref.set_input_data("in2", in2);
    auto outs_ref = net_ref.execute();

    // probe with the switch off: formation + order
    auto probe = program::build_program(engine, test_t, make_config(false));
    bool sum_formed = false;
    int32_t sum_dep = -1;
    if (probe->has_node("conv3") && probe->has_node("conv1") && probe->has_node("view")) {
        auto& c3 = probe->get_node("conv3");
        for (const auto& fd : c3.get_fused_primitives()) {
            if (!fd.is_type<eltwise>() || !fd.has_outer_dep()) continue;
            auto ft = onednn_eltwise_fusing_helpers::get_add_fusing_type(c3, fd);
            std::cout << "[FLAGS] conv3 fused eltwise add_fusing_type=" << static_cast<int>(ft)
                      << " (sum=" << static_cast<int>(onednn_eltwise_fusing_helpers::add_fusing_type::sum) << ")"
                      << " outer_dep=" << c3.get_dependencies()[fd.outer_dep_start_idx].first->id() << std::endl;
            // the sum must really write into the owner's buffer: the addend resolves (through views) to conv1, not to a reorder copy of it
            const auto owner = program_helpers::resolve_buffer_owner(*c3.get_dependencies()[fd.outer_dep_start_idx].first,
                                                                     program_helpers::view_resolution::settled_only).owner;
            if (ft == onednn_eltwise_fusing_helpers::add_fusing_type::sum &&
                onednn_eltwise_fusing_helpers::is_frozen_inplace_post_op(c3, fd.outer_dep_start_idx, eltwise_mode::sum) &&
                owner != nullptr && owner->id() == "conv1") {
                sum_formed = true;
                sum_dep = fd.outer_dep_start_idx;
            }
        }
        sum_formed = sum_formed && probe->get_node("view").can_be_optimized();
    }
    if (!sum_formed) {
        dump_flags(*probe, {"conv1", "view", "reader", "conv2", "conv2b", "conv3", "sum", "late"});
        GTEST_SKIP() << "construction not formed: the oneDNN sum into the view (frozen sum, live sum, cbo view whose owner is conv1) was not created by the passes";
    }
    const auto axis = exec_axis::build(*probe);
    if (!axis.valid()) {
        GTEST_SKIP() << "construction not formed: no valid exec_axis (queue type is not in_order)";
    }
    bool late_after = false;
    const auto pos_w = axis.position(probe->get_node("conv3"));
    for (const char* rid : {"reader", "late"}) {
        if (probe->has_node(rid)) {
            const auto pr = axis.position(probe->get_node(rid));
            if (pos_w && pr && *pr > *pos_w) late_after = true;
        }
    }
    std::cout << "[FLAGS] late_after=" << late_after << " sum_dep=" << sum_dep << std::endl;

    auto prog = program::build_program(engine, test_t, make_config(!switch_off));
    network net(prog, 0);
    net.set_input_data("in1", in1); net.set_input_data("in2", in2);
    auto outs = net.execute();
    dump_flags(*prog, {"conv1", "view", "reader", "conv2", "conv2b", "conv3", "sum", "late"});

    const auto* rep = prog->get_inplace_conflict_report();
    ASSERT_NE(rep, nullptr);
    auto& c3 = prog->get_node("conv3");
    size_t bad = 0;
    for (const char* id : {"out_reader", "out_sum"}) expect_close_f32(outs, outs_ref, id, stream, switch_off ? &bad : nullptr);
    if (late_reader) expect_close_f32(outs, outs_ref, "out_late", stream, switch_off ? &bad : nullptr);
    if (switch_off) {
        // Distinguishing case: the switch is off, so the sum is kept; if a reader runs after it the data must be wrong
        EXPECT_EQ(rep->skipped_reason, program_skip_reason::legacy_mode);
        EXPECT_TRUE(onednn_eltwise_fusing_helpers::is_frozen_inplace_post_op(c3, sum_dep, eltwise_mode::sum));
        if (!late_after) {
            GTEST_SKIP() << "construction not formed: no reader of the owner runs after the sum in this processing order";
        }
        EXPECT_GT(bad, 0u) << "switch off + a reader after the writer must observe the overwritten owner (sum into a view whose owner has a late reader)";
        return;
    }
    EXPECT_EQ(!rep->entries.empty(), late_after) << "downgrade iff some reader of the owner runs after the sum; " << rep->summary();
    EXPECT_EQ(onednn_eltwise_fusing_helpers::is_frozen_inplace_post_op(c3, sum_dep, eltwise_mode::sum), !late_after);
    if (late_after) {
        ASSERT_EQ(rep->entries.size(), 1u) << rep->summary();
        EXPECT_EQ(rep->entries[0].writer_id, "conv3");
        EXPECT_EQ(rep->downgrade_bits.count(wr_late_reader), 1u) << rep->summary();
        EXPECT_NE(onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(c3), sum_dep);
    }
}

// Sum into a view whose owner has another reader, with resolve_inplace_conflicts enabled. Each test probes the construction first (SKIP if the sum did not form) and expects a
// downgrade iff a reader of the owner runs after the sum; see run_sum_into_view.
TEST(inplace_alias_conflict_sum_into_view, onednn_sum_into_view_with_other_reader_fsv16) {
    run_sum_into_view(format::b_fs_yx_fsv16);
}

TEST(inplace_alias_conflict_sum_into_view, onednn_sum_into_view_with_other_reader_bfyx) {
    run_sum_into_view(format::bfyx);
}

// Same as above but the "view" is an optimized-out NEAREST resample of identical size (the pattern of the existing
// optimized_resample_to_onednn_sum_reuse_correctness test) and conv1 (the owner) gets an additional reader.
TEST(inplace_alias_conflict_sum_into_view, onednn_sum_into_resample_view_with_other_reader) {
    run_sum_into_view(format::b_fs_yx_fsv16, true);
}

// As above, plus a second reader of the owner conv1 that is forced (data dependency on the sum result) to run AFTER conv3.
TEST(inplace_alias_conflict_sum_into_view, onednn_sum_into_resample_view_with_late_reader) {
    run_sum_into_view(format::b_fs_yx_fsv16, true, true);
}

// the same constructions with the resolution switch OFF must give wrong data for the late reader (otherwise the downgrade is not needed).
TEST(inplace_alias_conflict_sum_into_view, switch_off_late_reader_is_wrong_resample_view) {
    run_sum_into_view(format::b_fs_yx_fsv16, true, true, /*switch_off=*/true);
}

TEST(inplace_alias_conflict_sum_into_view, switch_off_late_reader_is_wrong_reshape_view) {
    run_sum_into_view(format::b_fs_yx_fsv16, false, true, /*switch_off=*/true);
}

// ---------------------------------------------------------------------------------------------
// A oneDNN sum into an ancestor of a view: the sum overwrites A, A has two users {R, C-chain} where R
// is a cbo view of A, and R has another reader Y that runs AFTER the sum. The owner check only looks at the dependency of the sum writer
// (an owner other than A), the concat-slot and external-root rejections do not fire, hence the sum is formed and Y reads overwritten data.
//   A = conv1(in1); R = resample(A) (cbo view, same size); X = conv2(R); C = conv3(X) with sum(A) fused; Y = prod(R, relu(C)).
// the test first asserts that the sum is really formed; otherwise it reports "construction not formed" with GTEST_SKIP.
// ---------------------------------------------------------------------------------------------
TEST(inplace_alias_conflict_sum_into_view, onednn_sum_into_owner_with_late_reader_of_ancestor_view) {
    auto& engine = get_test_engine();
    auto& stream = get_test_stream();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "oneDNN (immad) not available on this device";
    }
    layout l1{ov::PartialShape{1, 16, 32, 32}, data_types::f16, format::bfyx};
    layout lw{ov::PartialShape{16, 16, 1, 1}, data_types::f16, format::bfyx};
    auto w = engine.allocate_memory(lw);
    {
        std::vector<ov::float16> wv(256);
        for (size_t o = 0; o < 16; o++)
            for (size_t i = 0; i < 16; i++)
                wv[o * 16 + i] = ov::float16((o == i) ? 0.5f : (((o + 2 * i) % 5 == 0) ? 0.125f : 0.f));
        set_values(w, wv);
    }
    auto in1 = engine.allocate_memory(l1);
    {
        std::vector<ov::float16> v1(l1.count());
        for (size_t i = 0; i < v1.size(); i++) v1[i] = ov::float16(static_cast<float>(i % 17) * 0.125f - 1.0f);
        set_values(in1, v1);
    }
    auto add_topo = [&](topology& t) {
        t.add(input_layout("in1", l1));
        t.add(data("w", w));
        t.add(convolution("A", input_info("in1"), "w", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
        t.add(resample("R", input_info("A"), tensor(1, 16, 32, 32), 1, ov::op::v4::Interpolate::InterpolateMode::NEAREST));
        t.add(convolution("X", input_info("R"), "w", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
        t.add(convolution("Cc", input_info("X"), "w", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
        t.add(eltwise("C", input_info("Cc"), input_info("A"), eltwise_mode::sum));
        t.add(activation("fC", input_info("C"), activation_func::relu));
        t.add(eltwise("Y", input_info("R"), input_info("fC"), eltwise_mode::prod));
        t.add(reorder("out_y", input_info("Y"), format::bfyx, data_types::f32));
        t.add(reorder("out_c", input_info("C"), format::bfyx, data_types::f32));
    };
    topology test_t, ref_t;
    add_topo(test_t);
    add_topo(ref_t);
    ov::intel_gpu::ImplementationDesc od = {format::b_fs_yx_fsv16, "", impl_types::onednn};
    auto make_config = [&](bool resolution_on) {
        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"A", od}, {"X", od}, {"Cc", od}, {"R", ov::intel_gpu::ImplementationDesc{format::b_fs_yx_fsv16, "", impl_types::ocl}}}));
        config.set_property(ov::intel_gpu::memory_optimization_mode(resolution_on ? ov::intel_gpu::MemoryOptMode::unified_pool
                                                                                              : ov::intel_gpu::MemoryOptMode::legacy));
        return config;
    };
    ExecutionConfig config_ref = get_test_default_config(engine);
    config_ref.set_property(ov::intel_gpu::optimize_data(false));

    network net_ref(engine, ref_t, config_ref);
    net_ref.set_input_data("in1", in1);
    auto outs_ref = net_ref.execute();

    // Probe with the switch OFF: the construction must really contain the formed sum into A (frozen sum AND live sum, outer
    // dependency A) and the cbo view R
    auto probe = program::build_program(engine, test_t, make_config(false));
    bool sum_formed = false;
    int32_t sum_dep = -1;
    if (probe->has_node("Cc") && probe->has_node("A") && probe->has_node("R")) {
        auto& c3 = probe->get_node("Cc");
        for (const auto& fd : c3.get_fused_primitives()) {
            if (fd.is_type<eltwise>() && fd.has_outer_dep()) {
                sum_formed = onednn_eltwise_fusing_helpers::get_add_fusing_type(c3, fd) == onednn_eltwise_fusing_helpers::add_fusing_type::sum &&
                             onednn_eltwise_fusing_helpers::is_frozen_inplace_post_op(c3, fd.outer_dep_start_idx, eltwise_mode::sum) &&
                             c3.get_dependencies()[fd.outer_dep_start_idx].first->id() == "A";
                sum_dep = fd.outer_dep_start_idx;
            }
        }
        sum_formed = sum_formed && probe->get_node("R").can_be_optimized();
    }
    if (!sum_formed) {
        dump_flags(*probe, {"A", "R", "X", "Cc", "C", "fC", "Y"});
        GTEST_SKIP() << "construction not formed: the oneDNN sum into A with the cbo view R was not created by the passes";
    }
    {
        // Y consumes relu(C) and reads the view R of A, so it runs after the writer by data dependency
        const auto axis = exec_axis::build(*probe);
        if (!axis.valid() || !(axis.position(probe->get_node("Cc")) && axis.position(probe->get_node("Y")) &&
                               *axis.position(probe->get_node("Cc")) < *axis.position(probe->get_node("Y")))) {
            GTEST_SKIP() << "construction not formed: Y does not run after the writer on a valid exec_axis";
        }
    }
    auto prog = program::build_program(engine, test_t, make_config(true));
    {
        const auto* rep = prog->get_inplace_conflict_report();
        ASSERT_NE(rep, nullptr);
        ASSERT_EQ(rep->entries.size(), 1u) << rep->summary();
        EXPECT_EQ(rep->entries[0].writer_id, "Cc");
        EXPECT_EQ(rep->downgrade_bits.count(wr_late_reader), 1u) << rep->summary();
        EXPECT_FALSE(onednn_eltwise_fusing_helpers::is_frozen_inplace_post_op(prog->get_node("Cc"), sum_dep, eltwise_mode::sum));
        EXPECT_NE(onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(prog->get_node("Cc")), sum_dep);
    }
    network net(prog, 0);
    net.set_input_data("in1", in1);
    auto outs = net.execute();
    // oneDNN fp16 vs the unoptimized OCL reference: a precision difference is not the defect, so compare with a tolerance (abs 2e-2 plus 5% of
    // the reference). The wrong data of the late reader differs by far more (observed: 0.0586 vs 0.0151, 0.0020 vs -0.0023 sign flips).
    auto expect_close = [&](const std::string& id) {
        const auto got = read_f32(outs.at(id), stream);
        const auto ref = read_f32(outs_ref.at(id), stream);
        ASSERT_EQ(got.size(), ref.size()) << id;
        size_t bad = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (std::abs(got[i] - ref[i]) > 2e-2f + 0.05f * std::abs(ref[i])) {
                ++bad;
            }
        }
        EXPECT_EQ(bad, 0u) << id << ": " << bad << " of " << got.size() << " elements differ beyond the fp16 tolerance";
    };
    expect_close("out_y");
    expect_close("out_c");
}
