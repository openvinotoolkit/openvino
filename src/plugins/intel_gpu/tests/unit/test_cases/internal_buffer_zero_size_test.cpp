// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Internal buffer descriptors of zero size.
//  - allocate_internal_buffers used to skip them and compact the vector, while it was indexed by the descriptor index afterwards, and the dynamic
//    path (realloc_intermediates) did not skip them: indices of the two paths disagreed.

#include "test_utils.h"

#include <cmath>
#include <functional>
#include <memory>
#include <vector>

#include "activation_inst.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "primitive_inst.h"
#include "program_node.h"

using namespace cldnn;
using namespace ::tests;

namespace {

using zero_desc_desc_fn = std::function<std::vector<BufferDescriptor>(const kernel_impl_params&)>;

struct zero_desc_host_abs_impl : public typed_primitive_impl<activation> {
    using parent = typed_primitive_impl<activation>;
    zero_desc_desc_fn descs;
    explicit zero_desc_host_abs_impl(zero_desc_desc_fn d, bool dynamic) : parent("zero_desc_host_abs", dynamic), descs(std::move(d)) {}
    const std::string& get_type_info() const override {
        static const std::string name = "zero_desc_host_abs_impl";
        return name;
    }
    std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params& p) const override {
        return descs(p);
    }
    void init_kernels(const kernels_cache&, const kernel_impl_params&) override {}
    std::unique_ptr<primitive_impl> clone() const override {
        auto c = std::make_unique<zero_desc_host_abs_impl>(descs, is_dynamic());
        c->m_manager = m_manager;
        return c;
    }
    event::ptr execute_impl(const std::vector<event::ptr>& events, activation_inst& instance) override {
        auto& stream = instance.get_network().get_stream();
        stream.wait_for_events(events);
        auto in = instance.dep_memory_ptr(0);
        auto out = instance.output_memory_ptr();
        cldnn::mem_lock<float, mem_lock_type::read> ip(in, stream);
        cldnn::mem_lock<float, mem_lock_type::write> op(out, stream);
        for (size_t i = 0; i < out->get_layout().count(); ++i) {
            op[i] = std::abs(ip[i]);
        }
        return stream.create_user_event(true);
    }
};

}  // namespace

TEST(internal_buffer_zero_size, zero_byte_descriptors_keep_descriptor_indices_usm_and_clmem) {
    auto run_on_engine = [](engine& eng, bool check_clmem_zero_alloc) {
        if (check_clmem_zero_alloc) {
            const layout zero_l{ov::PartialShape{0, 4}, data_types::f32, format::bfyx};
            memory::ptr zero_mem;
            OV_ASSERT_NO_THROW(zero_mem = eng.allocate_memory(zero_l, allocation_type::cl_mem, false));
            ASSERT_NE(zero_mem, nullptr);
            ASSERT_NE(zero_mem->get_mem_tracker(), nullptr);
            EXPECT_EQ(zero_mem->get_mem_tracker()->size(), 1u);
            auto strm = eng.create_stream(get_test_default_config(eng));
            EXPECT_NO_THROW(([&] {
                cldnn::mem_lock<uint8_t, mem_lock_type::read_write> lk(zero_mem, *strm);
                (void)lk;
            })());
        }

        // Static `[0, 64]` and `[64, 0]`
        for (bool zero_first : {true, false}) {
            topology t;
            t.add(input_layout("in", layout{ov::PartialShape{1, 16, 4, 4}, data_types::f32, format::bfyx}));
            t.add(activation("act", input_info("in"), activation_func::abs));
            t.add(activation("out", input_info("act"), activation_func::relu));

            ExecutionConfig cfg = get_test_default_config(eng);
            cfg.set_property(ov::intel_gpu::enable_memory_pool(true));
            auto prog = program::build_program(eng, t, cfg, false, false);
            auto& n = prog->get_node("act");
            auto fn = [zero_first](const kernel_impl_params&) {
                if (zero_first) {
                    return std::vector<BufferDescriptor>{BufferDescriptor(size_t{0}, ov::element::f32),
                                                         BufferDescriptor(size_t{64}, ov::element::f32)};
                }
                return std::vector<BufferDescriptor>{BufferDescriptor(size_t{64}, ov::element::f32),
                                                     BufferDescriptor(size_t{0}, ov::element::f32)};
            };
            auto wrapper = std::make_unique<zero_desc_host_abs_impl>(fn, false);
            wrapper->m_manager = n.get_selected_impl()->m_manager;
            n.set_selected_impl(std::move(wrapper));

            auto strm = eng.create_stream(cfg);
            network net(prog, strm, 0);
            auto in_m = eng.allocate_memory(layout{ov::PartialShape{1, 16, 4, 4}, data_types::f32, format::bfyx});
            std::vector<float> iv(256, -3.0f);
            set_values(in_m, iv);
            net.set_input_data("in", in_m);
            auto outs = net.execute();
            strm->finish();

            const auto& ims = net.get_primitive("act")->get_intermediates_memories();
            ASSERT_EQ(ims.size(), 2u);
            // the descriptor index is the vector index: the non-zero buffer must sit at its own index
            ASSERT_NE(ims[0], nullptr);
            ASSERT_NE(ims[1], nullptr);
            EXPECT_EQ(ims[zero_first ? 1 : 0]->size(), 64u * sizeof(float));
            cldnn::mem_lock<float, mem_lock_type::read> lk(outs.at("out").get_memory(), *strm);
            for (size_t i = 0; i < 256u; ++i) {
                EXPECT_EQ(lk[i], 3.0f);
            }
        }

        // Dynamic: the zero entry alternates between the first and the second descriptor ([0, 64] -> [64, 0] -> [0, 64] -> [64, 0])
        {
            size_t round_idx = 0;
            topology t;
            t.add(input_layout("in", layout{ov::PartialShape{-1, 16, 4, 4}, data_types::f32, format::bfyx}));
            t.add(activation("act", input_info("in"), activation_func::abs));
            t.add(activation("out", input_info("act"), activation_func::relu));

            ExecutionConfig cfg = get_test_default_config(eng);
            cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            cfg.set_property(ov::intel_gpu::enable_memory_pool(true));
            auto prog = program::build_program(eng, t, cfg, false, false);
            auto& n = prog->get_node("act");
            auto fn = [&round_idx](const kernel_impl_params&) {
                if (round_idx % 2 == 0) {
                    return std::vector<BufferDescriptor>{BufferDescriptor(size_t{0}, ov::element::f32),
                                                         BufferDescriptor(size_t{64}, ov::element::f32)};
                }
                return std::vector<BufferDescriptor>{BufferDescriptor(size_t{64}, ov::element::f32),
                                                     BufferDescriptor(size_t{0}, ov::element::f32)};
            };
            auto make_wrapper = [&]() {
                auto w = std::make_unique<zero_desc_host_abs_impl>(fn, true);
                if (n.get_selected_impl()) {
                    w->m_manager = n.get_selected_impl()->m_manager;
                }
                return w;
            };
            n.set_selected_impl(make_wrapper());

            auto strm = eng.create_stream(cfg);
            network net(prog, strm, 0);
            auto act_inst = net.get_primitive("act");
            for (int b : {1, 2, 1, 2}) {
                const layout rl{ov::PartialShape{b, 16, 4, 4}, data_types::f32, format::bfyx};
                auto in_m = eng.allocate_memory(rl);
                set_values(in_m, std::vector<float>(rl.count(), -2.0f));
                net.set_input_data("in", in_m);
                auto outs = net.execute();
                strm->finish();
                ASSERT_NE(dynamic_cast<zero_desc_host_abs_impl*>(act_inst->get_impl()), nullptr);
                const auto& ims = act_inst->get_intermediates_memories();
                ASSERT_EQ(ims.size(), 2u);
                ASSERT_NE(ims[0], nullptr);
                ASSERT_NE(ims[1], nullptr);
                EXPECT_EQ(ims[round_idx % 2 == 0 ? 1 : 0]->size(), 64u * sizeof(float));
                cldnn::mem_lock<float, mem_lock_type::read> lk(outs.at("out").get_memory(), *strm);
                for (size_t i = 0; i < rl.count(); ++i) {
                    EXPECT_EQ(lk[i], 2.0f);
                }
                ++round_idx;
            }
        }
    };

    run_on_engine(get_test_engine(), false);
    if (get_test_engine().type() == engine_types::ocl && get_test_engine().runtime_type() == runtime_types::ocl) {
        auto clmem_eng = create_test_engine(engine_types::ocl, runtime_types::ocl, /*allow_usm_mem=*/false);
        ASSERT_FALSE(clmem_eng->supports_allocation(allocation_type::usm_device));
        run_on_engine(*clmem_eng, true);
    }
}
