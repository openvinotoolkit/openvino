// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// On an integrated GPU, a large constant that owns page-aligned host data of the type the plugin uses, and whose
// producer marks it with the "owned_host_memory" rt_info key, is wrapped as a host buffer instead of being copied.
// The same weights in an unmarked constant over a caller's buffer, or at an unaligned address, are copied as before.
// The models must give the same results, and the wrapped one must allocate (almost) nothing for the weights.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"

#include "page_aligned_allocator.hpp"

namespace {
using ov::test::gpu::kPage;
using ov::test::gpu::PageAlignedAllocator;

constexpr size_t K = 1024, N = 1024;  // f16 weights: 2 MiB

// Copies can migrate to device USM during compilation. Imported OpenCL buffers use neither pool.
uint64_t usm_bytes(ov::Core& core) {
    const auto stats = core.get_property("GPU", ov::intel_gpu::memory_statistics);
    uint64_t bytes = 0;
    for (const auto* pool : {"usm_host", "usm_device"}) {
        if (const auto it = stats.find(pool); it != stats.end()) {
            bytes += it->second;
        }
    }
    return bytes;
}

// A model computing x + W. The constant is used as stored (no weight reorder), so its own allocation shows in the
// device memory statistics.
std::shared_ptr<ov::Model> make_model(const ov::Tensor& w_t, bool owned) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{static_cast<int64_t>(K), static_cast<int64_t>(N)});
    auto w = std::make_shared<ov::op::v0::Constant>(w_t);
    if (owned) {
        w->get_rt_info()["owned_host_memory"] = true;
    }
    return std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v1::Add>(x, w)}, ov::ParameterVector{x});
}

TEST(HostConstantZeroCopy, IntegratedGpuWrapsAlignedConstants) {
    ov::Core core;
    if (core.get_property("GPU", ov::device::type) != ov::device::Type::INTEGRATED) {
        GTEST_SKIP() << "integrated GPUs only";
    }
    if (core.get_property("GPU", ov::intel_gpu::runtime_type) != "OCL") {
        GTEST_SKIP() << "host constant wrapping requires OpenCL";
    }
    const auto caps = core.get_property("GPU", ov::device::capabilities);
    const bool has_usm = std::find(caps.begin(), caps.end(), ov::intel_gpu::capability::USM_MEMORY) != caps.end();
    const size_t bytes = K * N * sizeof(ov::float16);
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
    // owned, page-aligned weights (wrapped); the model keeps the only reference to them
    std::shared_ptr<ov::Model> owned_model;
    std::vector<char> values(bytes);
    {
        ov::Tensor owned(ov::element::f16, ov::Shape{K, N}, ov::Allocator(PageAlignedAllocator{}));
        auto* w = owned.data<ov::float16>();
        for (size_t i = 0; i < K * N; ++i) {
            w[i] = ov::float16(dist(rng));
        }
        std::memcpy(values.data(), w, bytes);
        owned_model = make_model(owned, true);
    }
    // the same values in a caller's page-aligned buffer without the marker, and at an unaligned address with it (copied)
    auto caller_storage = std::unique_ptr<char[]>(new char[bytes + 2 * kPage]);
    auto page_up = [](char* p) {
        return reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(p) + kPage - 1) / kPage * kPage);
    };
    char* caller = page_up(caller_storage.get());
    std::memcpy(caller, values.data(), bytes);
    auto unaligned_storage = std::unique_ptr<char[]>(new char[bytes + 2 * kPage]);
    char* unaligned = page_up(unaligned_storage.get()) + 64;
    std::memcpy(unaligned, values.data(), bytes);

    ov::Tensor x(ov::element::f16, ov::Shape{K, N});
    for (size_t i = 0; i < x.get_size(); ++i) {
        x.data<ov::float16>()[i] = ov::float16(dist(rng) * 20.f);
    }

    uint64_t before = usm_bytes(core);
    auto unmarked = core.compile_model(make_model(ov::Tensor(ov::element::f16, ov::Shape{K, N}, caller), false), "GPU");
    const uint64_t unmarked_bytes = usm_bytes(core) - before;
    before = usm_bytes(core);
    auto copied = core.compile_model(make_model(ov::Tensor(ov::element::f16, ov::Shape{K, N}, unaligned), true), "GPU");
    const uint64_t copied_bytes = usm_bytes(core) - before;
    before = usm_bytes(core);
    auto wrapped = core.compile_model(owned_model, "GPU");
    owned_model.reset();  // the compiled model alone keeps the wrapped weights alive
    const uint64_t wrapped_bytes = usm_bytes(core) - before;
    // an unmarked constant and an unaligned one are copied; the owned, marked one is not
    if (has_usm) {
        EXPECT_GE(unmarked_bytes, bytes);
        EXPECT_GE(copied_bytes, bytes);
        EXPECT_LT(wrapped_bytes + bytes / 2, copied_bytes) << "wrapped " << wrapped_bytes << " vs copied " << copied_bytes;
    }

    auto run = [&](ov::CompiledModel& cm) {
        auto req = cm.create_infer_request();
        req.set_input_tensor(x);
        req.infer();
        ov::Tensor out(req.get_output_tensor().get_element_type(), req.get_output_tensor().get_shape());
        req.get_output_tensor().copy_to(out);
        return out;
    };
    const auto a = run(copied);
    const auto b = run(wrapped);
    const auto c = run(unmarked);
    ASSERT_EQ(a.get_byte_size(), b.get_byte_size());
    EXPECT_EQ(std::memcmp(a.data(), b.data(), a.get_byte_size()), 0) << "wrapped and copied weights give different results";
    EXPECT_EQ(std::memcmp(a.data(), c.data(), a.get_byte_size()), 0) << "unmarked and copied weights give different results";
}

}  // namespace
