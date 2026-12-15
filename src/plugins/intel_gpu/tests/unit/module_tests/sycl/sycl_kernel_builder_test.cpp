// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#ifdef OV_GPU_WITH_SYCL_RT

#include "sycl_test_context.hpp"

#include "common_test_utils/test_assertions.hpp"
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
#include <limits>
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

// Only grid.x takes more than 65535 work-groups, so an NDRange with more than that along two dimensions fits no grid
// axis exchange. The NVIDIA backend refuses such a launch when it is recorded, before the kernel runs. Other backends
// would run its 2^32 work-items, so the test is NVIDIA only.
TEST(sycl_kernel_builder_grid_axes_nvidia, refuses_two_dimensions_beyond_65535) {
    auto ctx = create_sycl_test_context();
    auto& engine = *ctx.sycl_test_engine;
    auto& stream = *ctx.sycl_test_stream;
    if (engine.get_device_info().vendor_id != NVIDIA_VENDOR_ID) {
        GTEST_SKIP() << "Checks the error the NVIDIA backend gives";
    }
    const std::string source = R"__cl(
        __kernel void two_large_dimensions(__global uint* out) {
            out[0] = 1;
        }
    )__cl";
    const std::array<std::array<size_t, 3>, 3> globals = {{{65536, 65536, 1}, {65536, 1, 65536}, {1, 65536, 65536}}};

    const layout out_layout = {{1}, data_types::i32, format::bfyx};
    auto out = engine.allocate_memory(out_layout);
    for (const bool from_cached_binary : {false, true}) {
        SCOPED_TRACE(from_cached_binary ? "cached binary" : "source");
        kernel::ptr kern;
        ASSERT_NO_THROW(kern = build_single_kernel(engine, source, from_cached_binary));
        for (const auto& global : globals) {
            SCOPED_TRACE("global (" + std::to_string(global[0]) + ", " + std::to_string(global[1]) + ", " +
                         std::to_string(global[2]) + ")");
            kernel_arguments_desc args_desc;
            args_desc.workGroups.global = {global[0], global[1], global[2]};
            args_desc.workGroups.local = {1, 1, 1};
            args_desc.arguments = {{argument_desc::Types::OUTPUT, 0}};
            kernel_arguments_data args;
            args.outputs = {out};
            ASSERT_NO_THROW(stream.set_arguments(*kern, args_desc, args));
            OV_EXPECT_THROW(stream.enqueue_kernel(*kern, args_desc, args, {}, true),
                            ov::Exception,
                            ::testing::HasSubstr("does not fit a CUDA grid"));
        }
    }
}

namespace {

// A kernel that declares reqd_work_group_size(`reqd`). Each work-item writes, to the record of its global ID, its
// local sizes and its local IDs (8 bits per dimension). The record is located from the global ID and the global sizes
// passed as scalars, so that a wrong global ID shows as a record left unwritten or holding another work-item's IDs.
std::string reqd_size_source(const std::array<size_t, 3>& reqd) {
    return "__kernel __attribute__((reqd_work_group_size(" + std::to_string(reqd[0]) + ", " + std::to_string(reqd[1]) +
           ", " + std::to_string(reqd[2]) + R"__cl()))
    void reqd_size(__global uint* out, uint size0, uint size1, uint size2) {
        const size_t g0 = get_global_id(0);
        const size_t g1 = get_global_id(1);
        const size_t g2 = get_global_id(2);
        if (g0 >= size0 || g1 >= size1 || g2 >= size2) {
            return;
        }
        __global uint* record = out + ((g2 * size1 + g1) * size0 + g0) * 2;
        record[0] = (uint)(get_local_size(0) | (get_local_size(1) << 8) | (get_local_size(2) << 16));
        record[1] = (uint)(get_local_id(0) | (get_local_id(1) << 8) | (get_local_id(2) << 16));
    }
)__cl";
}
constexpr size_t reqd_size_record_words = 2;

// Runs `kern` over `global` with the local size `local` (empty for none), passing the global sizes as scalars, and
// returns the records it wrote; a record no work-item writes keeps unwritten_word.
std::vector<uint32_t> run_reqd_size_kernel(cldnn::engine& engine,
                                           cldnn::stream& stream,
                                           kernel& kern,
                                           const std::array<size_t, 3>& global,
                                           const std::vector<size_t>& local) {
    const size_t words = global[0] * global[1] * global[2] * reqd_size_record_words;
    const layout out_layout = {{static_cast<int64_t>(words)}, data_types::i32, format::bfyx};
    auto out = engine.allocate_memory(out_layout);
    std::vector<uint32_t> records(words, unwritten_word);
    out->copy_from(stream, records.data(), true);

    kernel_arguments_desc args_desc;
    args_desc.workGroups.global = {global[0], global[1], global[2]};
    args_desc.workGroups.local = local;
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

    stream.set_arguments(kern, args_desc, args);
    stream.enqueue_kernel(kern, args_desc, args, {}, true)->wait();
    out->copy_to(stream, records.data(), true);
    return records;
}

// A required work-group size and the NDRange to launch it over.
struct reqd_size_case {
    const char* name;
    std::array<size_t, 3> reqd;
    std::array<size_t, 3> global;
};

void PrintTo(const reqd_size_case& shape, std::ostream* os) {
    *os << shape.name;
}

// OpenCL runs a kernel that declares reqd_work_group_size and is launched without a local size with the required one.
// NVVM turns the attribute into a .reqntid directive, and CUDA refuses any other block, so the NVIDIA backend has to
// read it from the PTX rather than choose a block of its own. The first shape is a 16-wide requirement over 1024
// work-items, where that choice would take 256; the second requires a different size in every dimension.
const reqd_size_case reqd_size_cases[] = {
    {"x16", {16, 1, 1}, {1024, 1, 1}},
    {"xyz_8_4_2", {8, 4, 2}, {64, 16, 8}},
};

using reqd_size_param = std::tuple<reqd_size_case, bool>;

std::string reqd_size_param_name(const ::testing::TestParamInfo<reqd_size_param>& info) {
    return std::string(std::get<0>(info.param).name) + (std::get<1>(info.param) ? "_cached_binary" : "_source");
}

}  // namespace

class sycl_kernel_builder_reqd_work_group_size : public ::testing::TestWithParam<reqd_size_param> {};

// Launches a kernel that declares reqd_work_group_size without a local size, and checks that every work-item runs in a
// work-group of the required size, with the local ID its global ID gives.
TEST_P(sycl_kernel_builder_reqd_work_group_size, runs_with_required_size_without_local_size) {
    const reqd_size_case& shape = std::get<0>(GetParam());
    const bool from_cached_binary = std::get<1>(GetParam());

    auto ctx = create_sycl_test_context();
    kernel::ptr kern;
    ASSERT_NO_THROW(kern = build_single_kernel(*ctx.sycl_test_engine, reqd_size_source(shape.reqd), from_cached_binary));

    std::vector<uint32_t> records;
    ASSERT_NO_THROW(records = run_reqd_size_kernel(*ctx.sycl_test_engine, *ctx.sycl_test_stream, *kern, shape.global, {}));

    const uint32_t expected_size = static_cast<uint32_t>(shape.reqd[0] | (shape.reqd[1] << 8) | (shape.reqd[2] << 16));
    size_t mismatches = 0;
    std::ostringstream first_mismatch;
    for (size_t g2 = 0; g2 < shape.global[2]; ++g2) {
        for (size_t g1 = 0; g1 < shape.global[1]; ++g1) {
            for (size_t g0 = 0; g0 < shape.global[0]; ++g0) {
                const uint32_t expected_id = static_cast<uint32_t>((g0 % shape.reqd[0]) | ((g1 % shape.reqd[1]) << 8) |
                                                                   ((g2 % shape.reqd[2]) << 16));
                const uint32_t* actual =
                    &records[((g2 * shape.global[1] + g1) * shape.global[0] + g0) * reqd_size_record_words];
                if (actual[0] == expected_size && actual[1] == expected_id) {
                    continue;
                }
                if (mismatches++ == 0) {
                    first_mismatch << "global ID (" << g0 << ", " << g1 << ", " << g2 << "): got [0x" << std::hex
                                   << actual[0] << ", 0x" << actual[1] << "], expected [0x" << expected_size << ", 0x"
                                   << expected_id << std::dec << "] (packed local size, packed local ID)";
                }
            }
        }
    }
    EXPECT_EQ(mismatches, 0u) << "first mismatch at " << first_mismatch.str();
}

INSTANTIATE_TEST_SUITE_P(sycl_kernel_builder,
                         sycl_kernel_builder_reqd_work_group_size,
                         ::testing::Combine(::testing::ValuesIn(reqd_size_cases), ::testing::Bool()),
                         reqd_size_param_name);

// A local size other than the required one is an invalid launch (CL_INVALID_WORK_GROUP_SIZE on OpenCL). CUDA refuses
// it too, but from inside the command, where the error reaches the caller without its cause, so the NVIDIA backend
// refuses it when the launch is recorded, naming both sizes. Other backends report the error their own way.
TEST(sycl_kernel_builder_reqd_work_group_size_nvidia, refuses_other_local_size) {
    auto ctx = create_sycl_test_context();
    if (ctx.sycl_test_engine->get_device_info().vendor_id != NVIDIA_VENDOR_ID) {
        GTEST_SKIP() << "Checks the error the NVIDIA backend gives";
    }
    for (const bool from_cached_binary : {false, true}) {
        SCOPED_TRACE(from_cached_binary ? "cached binary" : "source");
        kernel::ptr kern;
        ASSERT_NO_THROW(kern = build_single_kernel(*ctx.sycl_test_engine, reqd_size_source({16, 1, 1}), from_cached_binary));
        try {
            run_reqd_size_kernel(*ctx.sycl_test_engine, *ctx.sycl_test_stream, *kern, {1024, 1, 1}, {32, 1, 1});
            ADD_FAILURE() << "A launch with a local size other than the required one succeeded";
        } catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find("reqd_work_group_size"), std::string::npos) << e.what();
        }
    }
}

class sycl_kernel_builder_local_layout : public ::testing::TestWithParam<bool> {};

TEST_P(sycl_kernel_builder_local_layout, separates_static_and_dynamic_shared_memory) {
    auto ctx = create_sycl_test_context();
    auto& engine = *ctx.sycl_test_engine;
    auto& stream = *ctx.sycl_test_stream;

    const std::string source = R"__cl(
        __kernel void local_layout(__global ulong* out, __local uchar* bytes, __local float4* vectors) {
            __local uint table[64];
            const uint index = get_local_id(0);
            table[index] = 1000 + index;
            vectors[index] = convert_float4((uint4)(2000, 3000, 4000, 5000) + index);
            if (index < 3) {
                bytes[index] = (uchar)(100 + index);
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            const uint neighbor = (index + 1) % 64;
            const float4 value = vectors[neighbor];
            __global ulong* record = out + 3 + 6 * index;
            record[0] = table[neighbor];
            record[1] = bytes[neighbor % 3];
            record[2] = (ulong)value.x;
            record[3] = (ulong)value.y;
            record[4] = (ulong)value.z;
            record[5] = (ulong)value.w;
            if (index == 0) {
                out[0] = (ulong)table;
                out[1] = (ulong)bytes;
                out[2] = (ulong)vectors;
            }
        }
    )__cl";
    kernel::ptr kern;
    ASSERT_NO_THROW(kern = build_single_kernel(engine, source, GetParam()));

    constexpr size_t work_items = 64;
    constexpr size_t byte_count = 3;
    constexpr size_t vector_bytes = work_items * 4 * sizeof(float);
    constexpr size_t table_bytes = work_items * sizeof(uint32_t);
    constexpr size_t address_words = 3;
    constexpr size_t record_words = 6;
    std::array<uint64_t, address_words + work_items * record_words> records;
    records.fill(std::numeric_limits<uint64_t>::max());
    const layout out_layout = {{static_cast<int64_t>(records.size())}, data_types::i64, format::bfyx};
    auto out = engine.allocate_memory(out_layout);
    ASSERT_NO_THROW(out->copy_from(stream, records.data(), true));

    kernel_arguments_desc args_desc;
    args_desc.workGroups.global = {work_items, 1, 1};
    args_desc.workGroups.local = {work_items, 1, 1};
    args_desc.arguments = {{argument_desc::Types::OUTPUT, 0},
                           {argument_desc::Types::LOCAL_MEMORY_SIZE, 0},
                           {argument_desc::Types::LOCAL_MEMORY_SIZE, 1}};
    args_desc.local_memory_args = {byte_count, vector_bytes};
    kernel_arguments_data args;
    args.outputs = {out};
    args.local_memory_args = &args_desc.local_memory_args;

    ASSERT_NO_THROW(stream.set_arguments(*kern, args_desc, args));
    ASSERT_NO_THROW(stream.enqueue_kernel(*kern, args_desc, args, {}, true)->wait());
    ASSERT_NO_THROW(out->copy_to(stream, records.data(), true));

    const uint64_t table = records[0];
    const uint64_t bytes = records[1];
    const uint64_t vectors = records[2];
    for (const auto address : {table, bytes, vectors}) {
        ASSERT_NE(address, std::numeric_limits<uint64_t>::max());
    }
    EXPECT_TRUE(bytes + byte_count <= vectors || vectors + vector_bytes <= bytes) << "bytes overlaps vectors";
    EXPECT_TRUE(table + table_bytes <= bytes || bytes + byte_count <= table) << "table overlaps bytes";
    EXPECT_TRUE(table + table_bytes <= vectors || vectors + vector_bytes <= table) << "table overlaps vectors";
    // OpenCL C aligns a float4 to 16 bytes, so vectors has to start on a 16-byte boundary even after the 3 bytes of
    // bytes: the layout has to pad between them rather than place vectors right after.
    EXPECT_EQ(vectors % (4 * sizeof(float)), 0u) << "vectors is not aligned for float4";

    for (size_t index = 0; index < work_items; ++index) {
        SCOPED_TRACE(index);
        const uint64_t neighbor = (index + 1) % work_items;
        const std::array<uint64_t, record_words> expected = {
            1000 + neighbor, 100 + neighbor % byte_count, 2000 + neighbor,
            3000 + neighbor, 4000 + neighbor, 5000 + neighbor};
        std::array<uint64_t, record_words> actual;
        std::copy_n(records.begin() + address_words + index * record_words, record_words, actual.begin());
        EXPECT_EQ(actual, expected);
    }
}

INSTANTIATE_TEST_SUITE_P(sycl_kernel_builder,
                         sycl_kernel_builder_local_layout,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) { return info.param ? "cached_binary" : "source"; });

// The NVIDIA backend places the __local arguments of a launch one after another in the dynamic shared memory, each at
// its alignment. __local sizes near 2^64, as a negative size converted to size_t gives, must not wrap that running
// offset: 16-byte-aligned sizes of SIZE_MAX and 1 would otherwise both get offset 0 and a total of 1 byte, within the
// device limit, and the arguments would overlap. Such a launch is refused.
TEST(sycl_kernel_builder_local_memory_nvidia, refuses_local_sizes_that_wrap) {
    auto ctx = create_sycl_test_context();
    auto& engine = *ctx.sycl_test_engine;
    auto& stream = *ctx.sycl_test_stream;
    if (engine.get_device_info().vendor_id != NVIDIA_VENDOR_ID) {
        GTEST_SKIP() << "Checks the error the NVIDIA backend gives";
    }
    const std::string source = R"__cl(
        __kernel void two_locals(__global uint* out, __local uint4* a, __local uint4* b) {
            out[get_global_id(0)] = 1;
        }
    )__cl";
    kernel::ptr kern;
    ASSERT_NO_THROW(kern = build_single_kernel(engine, source, false));

    const layout out_layout = {{16}, data_types::i32, format::bfyx};
    auto out = engine.allocate_memory(out_layout);
    kernel_arguments_desc args_desc;
    args_desc.workGroups.global = {16, 1, 1};
    args_desc.workGroups.local = {16, 1, 1};
    args_desc.arguments = {{argument_desc::Types::OUTPUT, 0},
                           {argument_desc::Types::LOCAL_MEMORY_SIZE, 0},
                           {argument_desc::Types::LOCAL_MEMORY_SIZE, 1}};
    args_desc.local_memory_args = {std::numeric_limits<size_t>::max(), 1};
    kernel_arguments_data args;
    args.outputs = {out};
    args.local_memory_args = &args_desc.local_memory_args;

    try {
        stream.set_arguments(*kern, args_desc, args);
        stream.enqueue_kernel(*kern, args_desc, args, {}, true)->wait();
        ADD_FAILURE() << "A launch whose __local argument sizes wrap the shared memory offsets succeeded";
    } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find("__local arguments need more than 2^64 bytes"), std::string::npos)
            << e.what();
    }
}

#endif  // OV_GPU_WITH_SYCL_RT
