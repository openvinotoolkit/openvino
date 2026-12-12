// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>
#include "registry/implementation_manager.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/runtime/layout.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "openvino/core/except.hpp"
#include "primitive_inst.h"
#include "test_utils.h"
#include "registry/registry.hpp"
#include "primitive_type_base.h"
#include <memory>

using namespace cldnn;
using namespace ::tests;


namespace cldnn {

struct some_primitive : public primitive_base<some_primitive> {
    CLDNN_DECLARE_PRIMITIVE(some_primitive)

    enum class SomeParameter {
        SUPPORTED_VALUE_ALL,
        SUPPORTED_VALUE_ONEDNN_1,
        SUPPORTED_VALUE_ONEDNN_2,
        SUPPORTED_VALUE_OCL_STATIC,
        SUPPORTED_VALUE_OCL_DYNAMIC_NULL_FALLBACK,
        SUPPORTED_VALUE_OCL_DYNAMIC_1,
        SUPPORTED_VALUE_OCL_DYNAMIC,
        UNSUPPORTED_VALUE_ALL
    };

    some_primitive() : primitive_base("", {}) {}
    some_primitive(const primitive_id& id, const std::vector<input_info>& inputs, SomeParameter p) : primitive_base(id, inputs), param(p) {}

    SomeParameter param;
};

template <>
struct typed_program_node<some_primitive> : public typed_program_node_base<some_primitive> {
    using parent = typed_program_node_base<some_primitive>;
    using parent::parent;
    typed_program_node(const std::shared_ptr<some_primitive> prim, program& prog) : parent(prim, prog) { support_padding_all(true); }
    std::vector<size_t> get_shape_infer_dependencies() const override { return {}; }
};

using some_primitive_node = typed_program_node<some_primitive>;

template <>
class typed_primitive_inst<some_primitive> : public typed_primitive_inst_base<some_primitive> {
public:

    using parent = typed_primitive_inst_base<some_primitive>;
    template<typename ShapeType>
    static std::vector<layout> calc_output_layouts(some_primitive_node const& /*node*/, const kernel_impl_params& impl_param) {
        if (!impl_param.input_layouts.empty())
            return { impl_param.get_input_layout(0) };
        return { layout{{1}, data_types::f32, format::bfyx}};
    }
    static layout calc_output_layout(some_primitive_node const& node, kernel_impl_params const& impl_param) {
        if (!impl_param.input_layouts.empty())
            return impl_param.get_input_layout(0);

        return { layout{{1}, data_types::f32, format::bfyx}};
    }
    static std::string to_string(some_primitive_node const& node) { OPENVINO_NOT_IMPLEMENTED; }

public:
    using parent::parent;
};
using some_primitive_inst = typed_primitive_inst<some_primitive>;

GPU_DEFINE_PRIMITIVE_TYPE_ID(some_primitive)


struct some_impl : public typed_primitive_impl<some_primitive>  {
    using parent = typed_primitive_impl<some_primitive>;
    using parent::parent;
    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::some_impl)

    std::unique_ptr<primitive_impl> clone() const override {
        return std::make_unique<some_impl>(*this);
    }

    some_impl() : parent("some_impl") {}

    event::ptr execute_impl(const std::vector<event::ptr>& events, some_primitive_inst& instance) override {
        return nullptr;
    }

    void init_kernels(const kernels_cache& kernels_cache, const kernel_impl_params& params) override {}

    static std::unique_ptr<primitive_impl> create(const program_node& node, const kernel_impl_params& params) {
        return std::make_unique<some_impl>();
    }
};

struct SomeImplementationManager : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("test::some_impl")
    SomeImplementationManager(shape_types shape_type, ValidateFunc vf) : ImplementationManager(impl_types::onednn, shape_type, vf) {}
    std::unique_ptr<primitive_impl> create_impl(const program_node& node, const kernel_impl_params& params) const override {
        return some_impl::create(node, params);
    }

    bool validate_impl(const program_node& node) const override {
        OPENVINO_ASSERT(node.is_type<some_primitive>());
        auto p = node.as<some_primitive>().get_primitive()->param;

        if (!one_of(p, { some_primitive::SomeParameter::SUPPORTED_VALUE_ALL,
                         some_primitive::SomeParameter::SUPPORTED_VALUE_ONEDNN_1,
                         some_primitive::SomeParameter::SUPPORTED_VALUE_ONEDNN_2 }))
            return false;
        return true;
    }

    in_out_fmts_t query_formats(const program_node& node) const override {
        return {{format::bfyx}, {format::bfyx}};
    }

    bool support_shapes(const kernel_impl_params& params) const override {
        return true;
    }
};

struct SomeDynamicImplementationManager : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("test::some_dynamic_impl")
    SomeDynamicImplementationManager(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, vf) {}
    std::unique_ptr<primitive_impl> create_impl(const program_node& node, const kernel_impl_params& params) const override {
        return some_impl::create(node, params);
    }

    bool validate_impl(const program_node& node) const override {
        OPENVINO_ASSERT(node.is_type<some_primitive>());
        auto p = node.as<some_primitive>().get_primitive()->param;

        if (!one_of(p, { some_primitive::SomeParameter::SUPPORTED_VALUE_ALL }))
            return false;
        return true;
    }

    in_out_fmts_t query_formats(const program_node& node) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }

    bool support_shapes(const kernel_impl_params& params) const override {
        return params.output_layouts[0].get_partial_shape()[0] == 1;
    }
};

// An impl manager whose create_impl returns nullptr to simulate impl creation failure
struct NullReturningImplementationManager : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("test::null_returning_impl")
    NullReturningImplementationManager(shape_types shape_type, ValidateFunc vf = nullptr)
        : ImplementationManager(impl_types::ocl, shape_type, vf) {}

    std::unique_ptr<primitive_impl> create_impl(const program_node& node, const kernel_impl_params& params) const override {
        // Intentionally return nullptr to test fallback behavior
        return nullptr;
    }

    bool validate_impl(const program_node& node) const override {
        return true;
    }

    in_out_fmts_t query_formats(const program_node& node) const override {
        // Return empty formats as this impl is never used in production path
        // Any future code that calls query_formats will get a valid empty response
        return {{}, {}};
    }

    bool support_shapes(const kernel_impl_params& params) const override {
        return true;
    }
};


}  // namespace cldnn

namespace ov {
namespace intel_gpu {

using namespace cldnn;

template<>
const std::vector<std::shared_ptr<cldnn::ImplementationManager>>& Registry<some_primitive>::get_implementations() {
    static bool initialize = true;

    if (initialize) {
        implementation_map<some_primitive>::add(impl_types::ocl, shape_types::static_shape, some_impl::create, {});
        implementation_map<some_primitive>::add(impl_types::ocl, shape_types::dynamic_shape, some_impl::create, {});
        initialize = false;
    }

    static const std::vector<std::shared_ptr<ImplementationManager>> impls = {
        OV_GPU_CREATE_INSTANCE_ONEDNN(SomeImplementationManager, shape_types::static_shape,
            [](const program_node& node) {
                auto p = node.as<some_primitive>().get_primitive()->param;
                if (one_of(p, { some_primitive::SomeParameter::SUPPORTED_VALUE_ONEDNN_1 }))
                    return true;
                return false;
        })
        OV_GPU_GET_INSTANCE_OCL(some_primitive, shape_types::static_shape,
            [](const program_node& node) {
                auto p = node.as<some_primitive>().get_primitive()->param;
                if (!one_of(p, { some_primitive::SomeParameter::SUPPORTED_VALUE_ALL,
                                 some_primitive::SomeParameter::SUPPORTED_VALUE_OCL_STATIC }))
                    return false;
                return true;
        })
        OV_GPU_CREATE_INSTANCE_ONEDNN(SomeImplementationManager, shape_types::static_shape,
            [](const program_node& node) {
                auto p = node.as<some_primitive>().get_primitive()->param;
                if (one_of(p, { some_primitive::SomeParameter::SUPPORTED_VALUE_ONEDNN_2 }))
                    return true;
                return false;
        })
        OV_GPU_CREATE_INSTANCE_OCL(NullReturningImplementationManager, shape_types::dynamic_shape,
            [](const program_node& node) {
                auto p = node.as<some_primitive>().get_primitive()->param;
                return p == some_primitive::SomeParameter::SUPPORTED_VALUE_OCL_DYNAMIC_NULL_FALLBACK;
        })
        OV_GPU_CREATE_INSTANCE_OCL(SomeDynamicImplementationManager, shape_types::dynamic_shape)
        OV_GPU_GET_INSTANCE_OCL(some_primitive, shape_types::dynamic_shape,
            [](const program_node& node) {
                auto p = node.as<some_primitive>().get_primitive()->param;
                if (!one_of(p, { some_primitive::SomeParameter::SUPPORTED_VALUE_ALL,
                                 some_primitive::SomeParameter::SUPPORTED_VALUE_OCL_DYNAMIC,
                                 some_primitive::SomeParameter::SUPPORTED_VALUE_OCL_DYNAMIC_NULL_FALLBACK }))
                    return false;
                return true;
        })
    };

    return impls;
}

}  // namespace intel_gpu
}  // namespace ov


TEST(impls_test, has_2_not_null_impls) {
    auto list = some_primitive::type_id()->get_all_implementations();
    ASSERT_EQ(list.size(), 6);
    for (size_t i = 0; i < list.size(); i++) {
        ASSERT_NE(list[i], nullptr) << " i = " << i;
    }

    ASSERT_EQ(list[0]->get_impl_type(), impl_types::onednn);
    ASSERT_EQ(list[1]->get_impl_type(), impl_types::ocl);
    ASSERT_EQ(list[2]->get_impl_type(), impl_types::onednn);
    ASSERT_EQ(list[3]->get_impl_type(), impl_types::ocl);
    ASSERT_EQ(list[4]->get_impl_type(), impl_types::ocl);
    ASSERT_EQ(list[5]->get_impl_type(), impl_types::ocl);

    ASSERT_EQ(list[0]->get_shape_type(), shape_types::static_shape);
    ASSERT_EQ(list[1]->get_shape_type(), shape_types::static_shape);
    ASSERT_EQ(list[2]->get_shape_type(), shape_types::static_shape);
    ASSERT_EQ(list[3]->get_shape_type(), shape_types::dynamic_shape);
    ASSERT_EQ(list[4]->get_shape_type(), shape_types::dynamic_shape);
    ASSERT_EQ(list[5]->get_shape_type(), shape_types::dynamic_shape);
}

TEST(impls_test, same_result_on_each_call) {
    auto list_1 = some_primitive::type_id()->get_all_implementations();
    auto list_2 = some_primitive::type_id()->get_all_implementations();
    ASSERT_EQ(list_1.size(), 6);
    ASSERT_EQ(list_2.size(), 6);
    for (size_t i = 0; i < list_1.size(); i++) {
        ASSERT_EQ(list_1[i], list_2[i]) << " i = " << i;
    }
}

TEST(impls_test, dynamic_impls_switch) {
    auto& engine = get_test_engine();
    topology t;
    t.add(input_layout("in", layout{{-1}, data_types::f32, format::bfyx}));
    t.add(some_primitive("name",  std::vector<input_info>{input_info{"in"}}, some_primitive::SomeParameter::SUPPORTED_VALUE_ALL));
    network net(engine, t, get_test_default_config(engine));
    auto inst = net.get_primitive("name");
    ASSERT_NE(inst, nullptr);

    auto impl_before_exec = inst->get_impl();
    ASSERT_NE(impl_before_exec, nullptr);
    auto impl_manager_before_exec = impl_before_exec->m_manager;
    ASSERT_NE(impl_manager_before_exec, nullptr);
    ASSERT_EQ(impl_manager_before_exec->get_type_info(), SomeDynamicImplementationManager::get_type_info_static());


    // {1} is supported by selected impl. Ensure it's not changed
    auto mem1 = engine.allocate_memory(layout{{1}, data_types::f32, format::bfyx});
    net.set_input_data("in", mem1);
    ASSERT_NO_THROW(net.execute());
    auto impl_exec_valid_shape = inst->get_impl();
    ASSERT_NE(impl_exec_valid_shape, nullptr);
    auto impl_manager_exec_valid_shape = impl_exec_valid_shape->m_manager;
    ASSERT_NE(impl_manager_exec_valid_shape, nullptr);
    ASSERT_EQ(impl_manager_exec_valid_shape->get_shape_type(), shape_types::dynamic_shape);
    ASSERT_EQ(impl_manager_exec_valid_shape->get_type_info(), SomeDynamicImplementationManager::get_type_info_static());


    // {2} is not supported by selected impl. Ensure it's changed to new dynamic impl
    auto mem2 = engine.allocate_memory(layout{{2}, data_types::f32, format::bfyx});
    net.set_input_data("in", mem2);
    ASSERT_NO_THROW(net.execute());

    auto impl_exec_invalid_shape = inst->get_impl();
    ASSERT_NE(impl_exec_invalid_shape, nullptr);
    auto impl_manager_exec_invalid_shape = impl_exec_invalid_shape->m_manager;
    ASSERT_NE(impl_manager_exec_invalid_shape, nullptr);
    ASSERT_EQ(impl_manager_exec_invalid_shape->get_shape_type(), shape_types::dynamic_shape);
    ASSERT_EQ(impl_manager_exec_invalid_shape->get_type_info(), ImplementationManagerLegacy<some_primitive>::get_type_info_static());


    // Infer with supported shape again. Previous dynamic impl must be used
    net.set_input_data("in", mem1);
    ASSERT_NO_THROW(net.execute());
    auto impl_exec_valid_shape1 = inst->get_impl();
    ASSERT_NE(impl_exec_valid_shape1, nullptr);
    auto impl_manager_exec_valid_shape1 = impl_exec_valid_shape1->m_manager;
    ASSERT_NE(impl_manager_exec_valid_shape1, nullptr);
    ASSERT_EQ(impl_manager_exec_valid_shape1->get_shape_type(), shape_types::dynamic_shape);
    ASSERT_EQ(impl_manager_exec_valid_shape1->get_type_info(), SomeDynamicImplementationManager::get_type_info_static());
}

using PrimitiveTypeTestParams =
    std::tuple<
        some_primitive::SomeParameter,
        impl_types,
        shape_types,
        bool, // expected has_impl result
        int,  // expected count of supported impls
        int  // expected count of available impl types
    >;

class PrimitiveTypeTest : public ::testing::TestWithParam<PrimitiveTypeTestParams> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<PrimitiveTypeTestParams> &obj) {
        auto param_value = std::get<0>(obj.param);
        auto impl_type = std::get<1>(obj.param);
        auto shape_type = std::get<2>(obj.param);
        std::stringstream s;
        s << "v=" << static_cast<int>(param_value) << "_impl=" << impl_type << "_shape=" << shape_type;
        return s.str();
    }
};

TEST_P(PrimitiveTypeTest, has_impl_for_test) {
    auto& v = GetParam();
    auto param_value = std::get<0>(v);
    auto impl_type = std::get<1>(v);
    auto shape_type = std::get<2>(v);
    auto expected_has_impl = std::get<3>(v);
    auto expected_impls_num = std::get<4>(v);
    auto expected_impl_types_num = std::get<5>(v);

    program p(get_test_engine(), get_test_default_config(get_test_engine()));
    auto prim = std::make_shared<some_primitive>("name",  std::vector<input_info>{}, param_value);
    auto& node = p.get_or_create(prim);
    node.recalc_output_layout();

#if OV_GPU_WITH_ONEDNN
    p.get_layout_optimizer().add_all_onednn_impls_optimization_attribute();
    if (param_value == some_primitive::SomeParameter::SUPPORTED_VALUE_ONEDNN_1 || param_value == some_primitive::SomeParameter::SUPPORTED_VALUE_ONEDNN_2) {
        p.get_layout_optimizer().enable_onednn_for<some_primitive>();
    }
#endif

    ASSERT_EQ(some_primitive::type_id()->has_impl_for(node, impl_type, shape_type), expected_has_impl) << (int)param_value;
    if (param_value != some_primitive::SomeParameter::UNSUPPORTED_VALUE_ALL)
        ASSERT_TRUE(some_primitive::type_id()->has_impl_for(node)) << (int)param_value;
    else
        ASSERT_FALSE(some_primitive::type_id()->has_impl_for(node)) << (int)param_value;

    node.set_preferred_impl_type(impl_type);
    auto supported_impls = some_primitive::type_id()->get_supported_implementations(node);
    ASSERT_EQ(supported_impls.size(), expected_impls_num) << (int)param_value;

    auto available_types = some_primitive::type_id()->get_available_impl_types(node);
    ASSERT_EQ(available_types.size(), expected_impl_types_num) << (int)param_value;
}

INSTANTIATE_TEST_SUITE_P(smoke, PrimitiveTypeTest,
    ::testing::ValuesIn(
     std::vector<PrimitiveTypeTestParams>{
         { some_primitive::SomeParameter::SUPPORTED_VALUE_ALL, impl_types::ocl, shape_types::static_shape, true, 3, 1},
         { some_primitive::SomeParameter::SUPPORTED_VALUE_OCL_STATIC, impl_types::ocl, shape_types::static_shape, true, 1, 1},
         { some_primitive::SomeParameter::SUPPORTED_VALUE_OCL_DYNAMIC_NULL_FALLBACK, impl_types::ocl, shape_types::dynamic_shape, true, 2, 1},
         { some_primitive::SomeParameter::SUPPORTED_VALUE_OCL_DYNAMIC, impl_types::ocl, shape_types::static_shape, false, 1, 1},
         { some_primitive::SomeParameter::SUPPORTED_VALUE_ONEDNN_1, impl_types::ocl, shape_types::static_shape, false, 1, 1},
         { some_primitive::SomeParameter::SUPPORTED_VALUE_ONEDNN_1, impl_types::onednn, shape_types::static_shape, true, 1, 1},
         { some_primitive::SomeParameter::SUPPORTED_VALUE_ONEDNN_2, impl_types::onednn, shape_types::static_shape, true, 1, 1},
         { some_primitive::SomeParameter::SUPPORTED_VALUE_ONEDNN_1, impl_types::onednn, shape_types::dynamic_shape, false, 1, 1},
         { some_primitive::SomeParameter::UNSUPPORTED_VALUE_ALL, impl_types::ocl, shape_types::static_shape, false, 0, 0},
         { some_primitive::SomeParameter::UNSUPPORTED_VALUE_ALL, impl_types::ocl, shape_types::dynamic_shape, false, 0, 0},
    }),
    PrimitiveTypeTest::get_test_case_name);

// Test: verify that find_impl skips impl managers whose create() returns nullptr
// and continues to the next available impl (fallback behavior)
TEST(impls_test, impl_create_null_fallback) {
    auto& engine = get_test_engine();

    topology topology;
    topology.add(input_layout("input", layout{{-1}, data_types::f32, format::bfyx}));
    topology.add(some_primitive("test_fallback",
                                std::vector<input_info>{input_info{"input"}},
                                some_primitive::SomeParameter::SUPPORTED_VALUE_OCL_DYNAMIC_NULL_FALLBACK));

    network net(engine, topology, get_test_default_config(engine));
    auto input_mem = engine.allocate_memory(layout{{2}, data_types::f32, format::bfyx});
    net.set_input_data("input", input_mem);
    ASSERT_NO_THROW(net.execute());

    auto inst = net.get_primitive("test_fallback");

    ASSERT_NE(inst, nullptr);
    ASSERT_NE(inst->get_impl(), nullptr);
    ASSERT_NE(inst->get_impl()->m_manager, nullptr);
    ASSERT_EQ(inst->get_impl()->m_manager->get_type_info(), ImplementationManagerLegacy<some_primitive>::get_type_info_static());
}

// Test: verify that OCL dynamic reorder impl is available for reorder nodes
// in shape-of subgraph when input is non-simple (b_fs_yx_fsv16) and output is simple (bfyx).
// Without the fix, the predicate incorrectly blocks OCL dynamic impl in this case,
// leaving only CPU impl which doesn't support fsv16 format.
TEST(impls_test, reorder_ocl_dynamic_available_in_shape_flow_with_nonsimple_input) {
    auto& engine = get_test_engine();
    program p(engine, get_test_default_config(engine));

    // Create input_layout node (prerequisite for reorder)
    auto in_layout = layout{ov::PartialShape{1, 16, {1, 64}, {1, 64}}, data_types::f32, format::b_fs_yx_fsv16};
    auto input_prim = std::make_shared<input_layout>("input", in_layout);
    auto& input_node = p.get_or_create(input_prim);

    // Create reorder node: fsv16 -> bfyx
    auto reorder_prim = std::make_shared<reorder>("reorder_test", input_info("input"), format::bfyx, data_types::f32);
    auto& reorder_node = p.get_or_create(reorder_prim);
    p.add_connection(input_node, reorder_node);
    reorder_node.recalc_output_layout();

    // Mark node as in shape-of subgraph (simulates what mark_shape_of_subgraphs pass does)
    reorder_node.set_in_shape_of_subgraph(true);

    // Get supported implementations - should include OCL dynamic impl
    auto supported_impls = reorder::type_id()->get_supported_implementations(reorder_node);

    // Check that at least one OCL dynamic impl is available
    bool has_ocl_dynamic = false;
    for (auto& impl : supported_impls) {
        if (impl->get_impl_type() == impl_types::ocl &&
            (impl->get_shape_type() & shape_types::dynamic_shape) == shape_types::dynamic_shape) {
            has_ocl_dynamic = true;
            break;
        }
    }

    ASSERT_TRUE(has_ocl_dynamic) << "OCL dynamic reorder impl should be available for "
                                    "non-simple(fsv16) -> simple(bfyx) reorder in shape-of subgraph";
}

#ifdef OV_GPU_VENDOR_NVIDIA
namespace {
bool has_onednn_reorder_impl(engine& engine, const layout& input_lay, const layout& output_lay) {
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::use_onednn(true));
    program p(engine, config);

    auto input_prim = std::make_shared<input_layout>("input", input_lay);
    auto& input_node = p.get_or_create(input_prim);
    auto reorder_prim = std::make_shared<reorder>("reorder", input_info("input"), output_lay);
    auto& reorder_node = p.get_or_create(reorder_prim);
    p.add_connection(input_node, reorder_node);
    reorder_node.recalc_output_layout();

    const auto supported_impls = reorder::type_id()->get_supported_implementations(reorder_node);
    return std::any_of(supported_impls.begin(), supported_impls.end(), [](const auto& impl) {
        return impl->get_impl_type() == impl_types::onednn;
    });
}

bool has_onednn_reorder_impl(const layout& input_lay, const layout& output_lay) {
    return has_onednn_reorder_impl(get_test_engine(), input_lay, output_lay);
}
}  // namespace

TEST(impls_test, reorder_onednn_rejects_unsupported_nvidia_cases) {
    const layout f32_bfyx{{1, 2, 2, 2}, data_types::f32, format::bfyx};
    const std::vector<data_types> unsupported_types = {
        data_types::i32,
        data_types::i4,
        data_types::u1,
        data_types::u2,
        data_types::u3,
        data_types::u4,
        data_types::u6,
        data_types::f4e2m1,
        data_types::f8e4m3,
        data_types::f8e5m2,
        data_types::f8e8m0,
    };

    for (const auto data_type : unsupported_types) {
        const layout unsupported_layout{{1, 2, 2, 2}, data_type, format::bfyx};
        EXPECT_FALSE(has_onednn_reorder_impl(unsupported_layout, f32_bfyx));
        EXPECT_FALSE(has_onednn_reorder_impl(f32_bfyx, unsupported_layout));
    }

    const layout i8_bfyx{{1, 2, 2, 2}, data_types::i8, format::bfyx};
    const layout u8_bfyx{{1, 2, 2, 2}, data_types::u8, format::bfyx};
    EXPECT_FALSE(has_onednn_reorder_impl(f32_bfyx, i8_bfyx));
    EXPECT_FALSE(has_onednn_reorder_impl(i8_bfyx, u8_bfyx));
    EXPECT_FALSE(has_onednn_reorder_impl(u8_bfyx, i8_bfyx));

    const layout blocked_f32{{1, 16, 2, 2}, data_types::f32, format::b_fs_yx_fsv16};
    EXPECT_FALSE(has_onednn_reorder_impl(blocked_f32, f32_bfyx));
    EXPECT_FALSE(has_onednn_reorder_impl(f32_bfyx, blocked_f32));
}

TEST(impls_test, reorder_onednn_rejects_lower_batch_padding_without_usm) {
    auto engine = create_test_engine(get_default_engine_type(), get_default_runtime_type(), false);
    engine->create_onednn_engine({});

    const layout f32_bfyx{{1, 2, 2, 2}, data_types::f32, format::bfyx};
    const layout padded_f32_bfyx{{1, 2, 2, 2},
                                 data_types::f32,
                                 format::bfyx,
                                 padding{{1, 0, 0, 0}, {0, 0, 0, 0}}};
    EXPECT_FALSE(has_onednn_reorder_impl(*engine, padded_f32_bfyx, f32_bfyx));
    EXPECT_FALSE(has_onednn_reorder_impl(*engine, f32_bfyx, padded_f32_bfyx));

    if (get_test_engine().use_unified_shared_memory()) {
        EXPECT_TRUE(has_onednn_reorder_impl(padded_f32_bfyx, f32_bfyx));
        EXPECT_TRUE(has_onednn_reorder_impl(f32_bfyx, padded_f32_bfyx));
    }
}
#endif
