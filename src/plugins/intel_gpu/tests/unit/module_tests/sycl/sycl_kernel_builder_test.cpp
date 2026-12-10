// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#ifdef OV_GPU_WITH_SYCL_RT

#include "sycl_test_context.hpp"

#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/event.hpp"
#include "intel_gpu/runtime/kernel_args.hpp"
#include "intel_gpu/runtime/kernel_builder.hpp"
#include "intel_gpu/runtime/kernel.hpp"
#include "intel_gpu/runtime/layout.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/stream.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <ostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using namespace cldnn;
using namespace sycl_tests;

// Build a trivial OpenCL C kernel from source via the SYCL kernel builder.
TEST(sycl_kernel_builder, build_from_source) {
    auto ctx = create_sycl_test_context();
    auto builder = ctx.sycl_test_engine->create_kernel_builder();
    ASSERT_NE(builder, nullptr);

    const std::string source = R"__cl(
        __kernel void test_add(__global const float* a,
                               __global const float* b,
                               __global float* c) {
            const uint i = get_global_id(0);
            c[i] = a[i] + b[i];
        }
    )__cl";

    std::vector<kernel::ptr> kernels;
    ASSERT_NO_THROW(builder->build_kernels(source.data(), source.size(),
                                           KernelFormat::SOURCE, "",
                                           kernels));
    ASSERT_EQ(kernels.size(), 1);
    EXPECT_EQ(kernels[0]->get_id(), "test_add");
}

// Verify the SOURCE -> get_binary() -> NATIVE_BIN roundtrip:
// a kernel compiled from source should produce a binary (SPIR-V) that can
// be fed back through build_kernels with NATIVE_BIN to recreate an
// equivalent kernel.
TEST(sycl_kernel_builder, build_from_cached_binary) {
    auto ctx = create_sycl_test_context();
    auto builder = ctx.sycl_test_engine->create_kernel_builder();
    ASSERT_NE(builder, nullptr);

    const std::string source = R"__cl(
        __kernel void test_mul(__global const float* in,
                               __global float* out) {
            const uint i = get_global_id(0);
            out[i] = in[i] * 2.0f;
        }
    )__cl";

    // Step 1: Build from source
    std::vector<kernel::ptr> source_kernels;
    ASSERT_NO_THROW(builder->build_kernels(source.data(), source.size(),
                                           KernelFormat::SOURCE, "",
                                           source_kernels));
    ASSERT_EQ(source_kernels.size(), 1);
    EXPECT_EQ(source_kernels[0]->get_id(), "test_mul");

    // Step 2: Extract binary (SPIR-V)
    std::vector<uint8_t> binary = source_kernels[0]->get_binary();
    ASSERT_FALSE(binary.empty());

    // Step 3: Rebuild from NATIVE_BIN
    std::vector<kernel::ptr> cached_kernels;
    ASSERT_NO_THROW(builder->build_kernels(binary.data(), binary.size(),
                                           KernelFormat::NATIVE_BIN, "",
                                           cached_kernels));
    ASSERT_EQ(cached_kernels.size(), 1);
    EXPECT_EQ(cached_kernels[0]->get_id(), source_kernels[0]->get_id());

    // Step 4: The rebuilt kernel should also produce a valid binary
    std::vector<uint8_t> binary2 = cached_kernels[0]->get_binary();
    EXPECT_EQ(binary, binary2);
}

namespace {

// Builds the one kernel of `source` from source, or, if `from_cached_binary`, rebuilds it from the binary the source
// build produces (PTX on NVIDIA), as a kernel loaded from the kernel cache is.
kernel::ptr build_single_kernel(cldnn::engine& engine, const std::string& source, bool from_cached_binary) {
    auto builder = engine.create_kernel_builder();
    std::vector<kernel::ptr> kernels;
    builder->build_kernels(source.data(), source.size(), KernelFormat::SOURCE, "", kernels);
    OPENVINO_ASSERT(kernels.size() == 1, "[GPU] Expected one kernel from the test source, got ", kernels.size());
    if (!from_cached_binary) {
        return kernels[0];
    }
    const std::vector<uint8_t> binary = kernels[0]->get_binary();
    std::vector<kernel::ptr> cached_kernels;
    builder->build_kernels(binary.data(), binary.size(), KernelFormat::NATIVE_BIN, "", cached_kernels);
    OPENVINO_ASSERT(cached_kernels.size() == 1,
                    "[GPU] Expected one kernel from the cached binary, got ", cached_kernels.size());
    return cached_kernels[0];
}

// Each work-item writes, to the record of its global ID, its group ID, the number of groups and its local ID (8 bits
// per dimension). The record is located from the global ID and the global sizes passed as scalars, not from
// get_global_size(), so that a wrong global ID shows as a record left unwritten or holding another work-item's IDs.
const std::string grid_axes_source = R"__cl(
    __kernel void grid_axes(__global uint* out, uint size0, uint size1, uint size2) {
        const size_t g0 = get_global_id(0);
        const size_t g1 = get_global_id(1);
        const size_t g2 = get_global_id(2);
        if (g0 >= size0 || g1 >= size1 || g2 >= size2) {
            return;
        }
        __global uint* record = out + ((g2 * size1 + g1) * size0 + g0) * 7;
        record[0] = (uint)get_group_id(0);
        record[1] = (uint)get_group_id(1);
        record[2] = (uint)get_group_id(2);
        record[3] = (uint)get_num_groups(0);
        record[4] = (uint)get_num_groups(1);
        record[5] = (uint)get_num_groups(2);
        record[6] = (uint)(get_local_id(0) | (get_local_id(1) << 8) | (get_local_id(2) << 16));
    }
)__cl";
constexpr size_t grid_axes_record_words = 7;
constexpr uint32_t unwritten_word = 0xFFFFFFFFu;

// An NDRange shape: the local size and the number of work-groups in each dimension.
struct grid_axes_case {
    const char* name;
    std::array<size_t, 3> local;
    std::array<size_t, 3> groups;
};

// Prints a shape by its name in gtest messages, rather than as raw bytes.
void PrintTo(const grid_axes_case& shape, std::ostream* os) {
    *os << shape.name;
}

// CUDA caps grid.y and grid.z at 65535, so the NVIDIA backend runs more work-groups along dimension 1 or 2 on grid.x and
// renames %ctaid / %nctaid in the PTX to match (apply_grid_layout in sycl_ptx_kernel.cpp). 65537 work-groups along a
// dimension launch only through that exchange, so these shapes cover swap_x_y and swap_x_z, and the plain shape the
// layout without one. The local sizes differ in every dimension, so that a local ID or a block extent taken from the
// wrong axis changes the result. On other backends the shapes are ordinary NDRanges and must give the same result.
const grid_axes_case grid_axes_cases[] = {
    {"plain", {1, 2, 3}, {2, 3, 2}},
    {"swap_x_y", {1, 2, 3}, {2, 65537, 2}},
    {"swap_x_z", {3, 1, 2}, {2, 2, 65537}},
};

// The parameter is the NDRange shape and whether the kernel is rebuilt from its cached binary.
using grid_axes_param = std::tuple<grid_axes_case, bool>;

std::string grid_axes_param_name(const ::testing::TestParamInfo<grid_axes_param>& info) {
    return std::string(std::get<0>(info.param).name) + (std::get<1>(info.param) ? "_cached_binary" : "_source");
}

}  // namespace

class sycl_kernel_builder_grid_axes : public ::testing::TestWithParam<grid_axes_param> {};

// Launches a kernel over an NDRange whose work-group count needs a grid-axis exchange on NVIDIA, and checks that every
// work-item sees the group ID, number of groups, global ID and local ID of the NDRange it was launched with.
TEST_P(sycl_kernel_builder_grid_axes, preserves_work_item_ids) {
    const grid_axes_case& shape = std::get<0>(GetParam());
    const bool from_cached_binary = std::get<1>(GetParam());

    auto ctx = create_sycl_test_context();
    auto& engine = *ctx.sycl_test_engine;
    auto& stream = *ctx.sycl_test_stream;
    kernel::ptr kern;
    ASSERT_NO_THROW(kern = build_single_kernel(engine, grid_axes_source, from_cached_binary));

    std::array<size_t, 3> global{};
    for (size_t d = 0; d < 3; ++d) {
        global[d] = shape.local[d] * shape.groups[d];
    }
    const size_t work_items = global[0] * global[1] * global[2];
    const size_t words = work_items * grid_axes_record_words;

    // Every word starts as unwritten_word, so a record no work-item writes is reported too.
    const layout out_layout = {{static_cast<int64_t>(words)}, data_types::i32, format::bfyx};
    auto out = engine.allocate_memory(out_layout);
    std::vector<uint32_t> records(words, unwritten_word);
    ASSERT_NO_THROW(out->copy_from(stream, records.data(), true));

    kernel_arguments_desc args_desc;
    args_desc.workGroups.global = {global[0], global[1], global[2]};
    args_desc.workGroups.local = {shape.local[0], shape.local[1], shape.local[2]};
    args_desc.arguments = {{argument_desc::Types::OUTPUT, 0},
                           {argument_desc::Types::SCALAR, 0},
                           {argument_desc::Types::SCALAR, 1},
                           {argument_desc::Types::SCALAR, 2}};
    for (size_t d = 0; d < 3; ++d) {
        scalar_desc size{};
        size.t = scalar_desc::Types::UINT32;
        size.v.u32 = static_cast<uint32_t>(global[d]);
        args_desc.scalars.push_back(size);
    }
    kernel_arguments_data args;
    args.outputs = {out};
    args.scalars = &args_desc.scalars;

    ASSERT_NO_THROW(stream.set_arguments(*kern, args_desc, args));
    event::ptr ev;
    ASSERT_NO_THROW(ev = stream.enqueue_kernel(*kern, args_desc, args, {}, true));
    ASSERT_NO_THROW(ev->wait());
    ASSERT_NO_THROW(out->copy_to(stream, records.data(), true));

    size_t mismatches = 0;
    std::ostringstream first_mismatch;
    for (size_t g2 = 0; g2 < global[2]; ++g2) {
        for (size_t g1 = 0; g1 < global[1]; ++g1) {
            for (size_t g0 = 0; g0 < global[0]; ++g0) {
                const std::array<size_t, 3> gid = {g0, g1, g2};
                std::array<uint32_t, grid_axes_record_words> expected{};
                for (size_t d = 0; d < 3; ++d) {
                    expected[d] = static_cast<uint32_t>(gid[d] / shape.local[d]);
                    expected[3 + d] = static_cast<uint32_t>(shape.groups[d]);
                }
                expected[6] = static_cast<uint32_t>((gid[0] % shape.local[0]) | ((gid[1] % shape.local[1]) << 8) |
                                                    ((gid[2] % shape.local[2]) << 16));
                const uint32_t* actual = &records[((g2 * global[1] + g1) * global[0] + g0) * grid_axes_record_words];
                if (std::equal(expected.begin(), expected.end(), actual)) {
                    continue;
                }
                if (mismatches++ == 0) {
                    first_mismatch << "global ID (" << g0 << ", " << g1 << ", " << g2 << "): got [";
                    for (size_t w = 0; w < grid_axes_record_words; ++w) {
                        first_mismatch << (w ? ", " : "") << "0x" << std::hex << actual[w] << std::dec;
                    }
                    first_mismatch << "], expected [";
                    for (size_t w = 0; w < grid_axes_record_words; ++w) {
                        first_mismatch << (w ? ", " : "") << "0x" << std::hex << expected[w] << std::dec;
                    }
                    first_mismatch << "] (group ID x3, number of groups x3, packed local ID)";
                }
            }
        }
    }
    EXPECT_EQ(mismatches, 0u) << "of " << work_items << " work-items; first mismatch at " << first_mismatch.str();
}

INSTANTIATE_TEST_SUITE_P(sycl_kernel_builder,
                         sycl_kernel_builder_grid_axes,
                         ::testing::Combine(::testing::ValuesIn(grid_axes_cases), ::testing::Bool()),
                         grid_axes_param_name);

#endif  // OV_GPU_WITH_SYCL_RT
