// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Queue guards of memory_optimization_mode=unified_pool (the interval pool assumes in-order execution):
//   P-G2  (L24)  : a blob compiled for an in-order queue with unified_pool must not be imported with an out-of-order queue.
//   P-G2b (L24b) : an external out-of-order queue (queue type is detected from the handle, not from the config) is rejected
//                  when the config asks for unified_pool.
// The explicit legacy mode has no such guard (controls below). Converted from the guards of the removed
// GPU_ENABLE_INORDER_LIFETIME_RESTRICTIONS switch.

#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/subgraph_builders/conv_pool_relu.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

#ifdef OV_GPU_WITH_OCL_RT
#    include "openvino/runtime/intel_gpu/ocl/ocl.hpp"
#    include "remote_tensor_tests/helpers.hpp"
#endif

namespace {

// The options are release-internal: a user cannot pass them through Core properties (PluginConfig::set_user_property rejects them), the supported
// route is the environment (applied after finalize_impl, therefore also over the oneDNN "force in-order" rule and over an imported blob).
// oneDNN forces an in-order queue unless use_onednn is decided explicitly, which would make the out-of-order variants vacuous.
struct env_guard {
    std::vector<std::string> names;
    void set(const std::string& name, const std::string& value) {
#ifdef _WIN32
        _putenv_s(name.c_str(), value.c_str());
#else
        ::setenv(name.c_str(), value.c_str(), 1);
#endif
        names.push_back(name);
    }
    ~env_guard() {
        for (const auto& n : names) {
#ifdef _WIN32
            _putenv_s(n.c_str(), "");
#else
            ::unsetenv(n.c_str());
#endif
        }
    }
};

void set_compile_env(env_guard& g, const char* queue, bool unified) {
    g.set("OV_GPU_QUEUE_TYPE", queue);
    g.set("OV_GPU_USE_ONEDNN", "0");
    g.set("OV_GPU_MEMORY_OPTIMIZATION_MODE", unified ? "unified_pool" : "legacy");
}

class MemoryModeQueueGuard : public ::testing::Test {
public:
    std::shared_ptr<ov::Model> model;
    void SetUp() override {
        model = ov::test::utils::make_conv_pool_relu();
    }
};

// L24. Export with in_order + unified_pool; importing with an out-of-order queue override throws, importing unchanged works.
TEST_F(MemoryModeQueueGuard, L24_import_overriding_queue_to_out_of_order_throws) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled;
    std::stringstream blob;
    {
        env_guard env;
        set_compile_env(env, "in-order", true);
        OV_ASSERT_NO_THROW(compiled = core.compile_model(model, ov::test::utils::DEVICE_GPU));
        OV_ASSERT_NO_THROW(compiled.export_model(blob));
    }

    {   // control: imported unchanged, it infers
        std::stringstream in(blob.str());
        ov::CompiledModel imported;
        OV_ASSERT_NO_THROW(imported = core.import_model(in, ov::test::utils::DEVICE_GPU));
        auto req = imported.create_infer_request();
        req.set_input_tensor(ov::test::utils::create_and_fill_tensor(imported.input().get_element_type(), imported.input().get_shape()));
        OV_ASSERT_NO_THROW(req.infer());
    }
    {   // the override that invalidates the restrictions (the blob keeps the compile-time mode; only the queue type is overridden)
        env_guard env;
        env.set("OV_GPU_QUEUE_TYPE", "out-of-order");
        env.set("OV_GPU_USE_ONEDNN", "0");
        std::stringstream in(blob.str());
        EXPECT_THROW(core.import_model(in, ov::test::utils::DEVICE_GPU), ov::Exception);
    }
}

// L24 control: a blob compiled with the explicit legacy mode can still be imported as out-of-order (the guard must not fire in legacy).
TEST_F(MemoryModeQueueGuard, L24_control_legacy_import_as_out_of_order_works) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    ov::CompiledModel compiled;
    std::stringstream blob;
    {
        env_guard env;
        set_compile_env(env, "in-order", false);
        OV_ASSERT_NO_THROW(compiled = core.compile_model(model, ov::test::utils::DEVICE_GPU));
        OV_ASSERT_NO_THROW(compiled.export_model(blob));
    }
    ov::CompiledModel imported;
    env_guard env;
    env.set("OV_GPU_QUEUE_TYPE", "out-of-order");
    env.set("OV_GPU_USE_ONEDNN", "0");
    OV_ASSERT_NO_THROW(imported = core.import_model(blob, ov::test::utils::DEVICE_GPU));
}

#ifdef OV_GPU_WITH_OCL_RT
// L24b. The shared queue created by the OpenCL helper is out-of-order (CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE).
TEST_F(MemoryModeQueueGuard, L24b_external_out_of_order_queue_with_unified_pool_throws) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    auto ocl_instance = std::make_shared<OpenCL>();
    auto remote_context = ov::intel_gpu::ocl::ClContext(core, ocl_instance->_queue.get());
    // control: the external out-of-order queue works when config also specifies out-of-order
    {
        env_guard env;
        set_compile_env(env, "out-of-order", false);
        OV_ASSERT_NO_THROW(core.compile_model(model, remote_context));
    }
    // config says in-order + unified_pool, the stream behind the handle is out-of-order -> rejected (P-G2b)
    {
        env_guard env;
        set_compile_env(env, "in-order", true);
        EXPECT_THROW(core.compile_model(model, remote_context), ov::Exception);
    }
}

// L24c (M2). The blob was compiled with unified_pool; the import call overrides the mode to legacy and uses an external out-of-order queue. The
// restrictions inside the blob are still the in-order ones, so the guard must fire although the runtime mode is legacy.
TEST_F(MemoryModeQueueGuard, L24c_import_with_the_mode_overridden_to_legacy_and_an_external_ooo_queue_throws) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    ov::Core core;
    std::stringstream blob;
    {
        env_guard env;
        set_compile_env(env, "in-order", true);
        ov::CompiledModel compiled;
        OV_ASSERT_NO_THROW(compiled = core.compile_model(model, ov::test::utils::DEVICE_GPU));
        OV_ASSERT_NO_THROW(compiled.export_model(blob));
    }
    auto ocl_instance = std::make_shared<OpenCL>();
    auto remote_context = ov::intel_gpu::ocl::ClContext(core, ocl_instance->_queue.get());
    {   // control: a blob compiled for out-of-order imports fine onto the external out-of-order queue
        std::stringstream plain;
        {
            env_guard env;
            set_compile_env(env, "out-of-order", false);
            ov::CompiledModel compiled;
            OV_ASSERT_NO_THROW(compiled = core.compile_model(model, ov::test::utils::DEVICE_GPU));
            OV_ASSERT_NO_THROW(compiled.export_model(plain));
        }
        env_guard env;
        set_compile_env(env, "out-of-order", false);
        OV_ASSERT_NO_THROW(core.import_model(plain, remote_context));
    }
    env_guard env;
    set_compile_env(env, "in-order", false);   // runtime mode overridden to legacy (and queue kept in-order)
    EXPECT_THROW(core.import_model(blob, remote_context), ov::Exception);
}
#endif  // OV_GPU_WITH_OCL_RT

}  // namespace
