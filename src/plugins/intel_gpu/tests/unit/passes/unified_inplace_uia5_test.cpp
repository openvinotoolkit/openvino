// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA-5: cache key and import mode consistency of memory_optimization_mode (design 20 r3.opus.3, 3.7 item 2, slice 12).
//
//   T-UIA5-1a  memory_optimization_mode and every release-internal pool switch stay out of the caching properties, and querying the caching properties
//              (what core does to compute the cache key) does not throw
//   T-UIA5-1b  unified compile, import without a mode override: the compile-time mode wins, output is correct (N-13)
//   T-UIA5-1c  legacy compile, import without a mode override: legacy behaviour, output is correct
//   T-UIA5-1d  a mode override on import (environment variable) is rejected loudly in both directions instead of silently mixing the restrictions
//              of one mode with the pool of the other
#include "test_utils.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/core.hpp"

using namespace ::tests;

namespace {

#define UIA5_REQUIRE_OCL(eng)                                                               \
    if ((eng).type() != cldnn::engine_types::ocl || (eng).runtime_type() != cldnn::runtime_types::ocl) { \
        GTEST_SKIP() << "UIA-5 import tests use the OCL plugin path (uncovered on this engine)"; \
    }

std::shared_ptr<ov::Model> uia5_relu_model() {
    auto p = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 4});
    auto r = std::make_shared<ov::op::v0::Relu>(p);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(r)}, ov::ParameterVector{p});
}

// release-internal options are reachable through the environment only (OV_GPU_<NAME>); restored on scope exit
struct uia5_env_guard {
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
    ~uia5_env_guard() {
        for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
            if (it->second == "\x01unset") {
                unsetenv(it->first.c_str());
            } else {
                setenv(it->first.c_str(), it->second.c_str(), 1);
            }
        }
    }
};

std::string export_with_mode(ov::Core& core, const char* mode) {
    uia5_env_guard env;
    env.set("OV_GPU_MEMORY_OPTIMIZATION_MODE", mode);
    env.set("OV_GPU_QUEUE_TYPE", "in-order");
    env.set("OV_GPU_USE_ONEDNN", "0");
    auto compiled = core.compile_model(uia5_relu_model(), "GPU");
    std::stringstream ss;
    compiled.export_model(ss);
    return ss.str();
}

// mode == nullptr: the environment variable is not set at all (default behaviour on import)
void import_and_check(ov::Core& core, const std::string& blob, const char* mode) {
    uia5_env_guard env;
    env.set("OV_GPU_MEMORY_OPTIMIZATION_MODE", mode);
    env.set("OV_GPU_QUEUE_TYPE", "in-order");
    env.set("OV_GPU_USE_ONEDNN", "0");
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
}

}  // namespace

TEST(unified_inplace_uia5, T1a_pool_switches_are_not_caching_properties) {
    auto& eng = get_test_engine();
    UIA5_REQUIRE_OCL(eng);
    ov::Core core;
    std::vector<ov::PropertyName> caching;
    ASSERT_NO_THROW(caching = core.get_property("GPU", ov::internal::caching_properties));
    const std::vector<std::string> names = {ov::intel_gpu::memory_optimization_mode.name(),
                                            ov::intel_gpu::enable_concat_holder_pool.name(),
                                            ov::intel_gpu::enable_dynamic_concat_holder_pool.name(),
                                            ov::intel_gpu::enable_sum_root_pool.name(),
                                            ov::intel_gpu::enable_inorder_lifetime_restrictions.name(),
                                            ov::intel_gpu::enable_inplace_conflict_resolution.name(),
                                            ov::intel_gpu::enable_alias_shadow_validation.name()};
    for (const auto& n : names) {
        EXPECT_EQ(std::find(caching.begin(), caching.end(), n), caching.end()) << n << " must not be part of the cache key";
    }
}

TEST(unified_inplace_uia5, T1b_unified_blob_imported_without_override_keeps_the_compile_time_mode) {
    auto& eng = get_test_engine();
    UIA5_REQUIRE_OCL(eng);
    ov::Core core;
    const auto blob = export_with_mode(core, "unified_pool");
    EXPECT_NO_THROW(import_and_check(core, blob, nullptr));
}

TEST(unified_inplace_uia5, T1c_legacy_blob_imported_without_override_keeps_legacy) {
    auto& eng = get_test_engine();
    UIA5_REQUIRE_OCL(eng);
    ov::Core core;
    const auto blob = export_with_mode(core, "legacy");
    EXPECT_NO_THROW(import_and_check(core, blob, nullptr));
}

TEST(unified_inplace_uia5, T1d_mode_override_on_import_is_rejected_in_both_directions) {
    auto& eng = get_test_engine();
    UIA5_REQUIRE_OCL(eng);
    ov::Core core;
    const auto unified_blob = export_with_mode(core, "unified_pool");
    const auto legacy_blob = export_with_mode(core, "legacy");
    EXPECT_ANY_THROW(import_and_check(core, unified_blob, "legacy"));
    EXPECT_ANY_THROW(import_and_check(core, legacy_blob, "unified_pool"));
    // same mode as at compile time is accepted
    EXPECT_NO_THROW(import_and_check(core, unified_blob, "unified_pool"));
    EXPECT_NO_THROW(import_and_check(core, legacy_blob, "legacy"));
}
