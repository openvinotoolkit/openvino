// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

#ifdef GPU_DEBUG_CONFIG

#    include <cstring>
#    include <iomanip>
#    include <limits>
#    include <random>
#    include <sstream>

#    include "debug_buffer_inspect.hpp"
#    include "debug_buffer_inspect_gpu.hpp"
#    include "intel_gpu/runtime/layout.hpp"
#    include "openvino/core/type/bfloat16.hpp"
#    include "openvino/core/type/float16.hpp"

using namespace cldnn;
using namespace ::tests;

namespace {

struct inspect_layout_param {
    ov::PartialShape shape;
    format fmt;
    std::vector<ov::Dimension::value_type> pad_lower;
    std::vector<ov::Dimension::value_type> pad_upper;
};

std::string param_to_string(const inspect_layout_param& p) {
    std::stringstream ss;
    ss << p.shape << " " << p.fmt.to_string() << " pad_l[";
    for (auto v : p.pad_lower) {
        ss << v << ",";
    }
    ss << "] pad_u[";
    for (auto v : p.pad_upper) {
        ss << v << ",";
    }
    ss << "]";
    return ss.str();
}

layout make_layout(const inspect_layout_param& p) {
    if (p.pad_lower.empty() && p.pad_upper.empty()) {
        return layout(p.shape, data_types::f16, p.fmt);
    }
    return layout(p.shape, data_types::f16, p.fmt, padding(p.pad_lower, p.pad_upper));
}

uint32_t to_bits(float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// Compares buffer_offset_formula and the offset table against layout::get_linear_offset() for every element
void check_all_offsets(const layout& l, const std::string& name) {
    const auto formula_opt = buffer_offset_formula::from_layout(l);
    ASSERT_TRUE(formula_opt.has_value()) << name;
    const auto& formula = *formula_opt;

    const auto t = l.get_tensor();
    const int64_t dims[7] = {t.group[0], t.batch[0], t.feature[0], t.spatial[3], t.spatial[2], t.spatial[1], t.spatial[0]};
    for (int d = 0; d < 7; ++d) {
        ASSERT_EQ(formula.dim(d), dims[d]) << name << " dim " << d;
    }

    // Reference offsets in logical order: all elements, and the elements of the first batch
    std::vector<int64_t> expected;
    std::vector<int64_t> expected_first_batch;
    expected.reserve(static_cast<size_t>(formula.num_logical_elems()));
    int64_t coord[buffer_offset_formula::n_logical_dims] = {};
    for (coord[0] = 0; coord[0] < dims[0]; ++coord[0]) {
        for (coord[1] = 0; coord[1] < dims[1]; ++coord[1]) {
            for (coord[2] = 0; coord[2] < dims[2]; ++coord[2]) {
                for (coord[3] = 0; coord[3] < dims[3]; ++coord[3]) {
                    for (coord[4] = 0; coord[4] < dims[4]; ++coord[4]) {
                        for (coord[5] = 0; coord[5] < dims[5]; ++coord[5]) {
                            for (coord[6] = 0; coord[6] < dims[6]; ++coord[6]) {
                                tensor coord_tensor(group(coord[0]), batch(coord[1]), feature(coord[2]), spatial(coord[6], coord[5], coord[4], coord[3]));
                                const auto ref = static_cast<int64_t>(l.get_linear_offset(coord_tensor));
                                const auto got = formula.offset_of(coord);
                                ASSERT_EQ(got, ref) << name << " at g" << coord[0] << " b" << coord[1] << " f" << coord[2] << " w" << coord[3] << " z"
                                                    << coord[4] << " y" << coord[5] << " x" << coord[6];
                                expected.push_back(ref);
                                if (coord[1] == 0) {
                                    expected_first_batch.push_back(ref);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    auto visit_all = [](const buffer_offset_table& table) {
        std::vector<int64_t> visited;
        table.for_rows(0, table.rows(), [&](int64_t row_base) {
            for (int64_t i = 0; i < table.row_length(); ++i) {
                visited.push_back(row_base + table.inner_offsets()[i]);
            }
        });
        return visited;
    };

    // Offset table visits elements exactly in logical order
    const buffer_offset_table table(formula, formula.dim(buffer_offset_formula::dim_b));
    ASSERT_EQ(visit_all(table), expected) << name;
    // Starting in the middle gives the same rows
    if (table.rows() > 2) {
        const int64_t mid = table.rows() / 2 + 1;
        int64_t n_visited = 0;
        table.for_rows(mid, mid + 1, [&](int64_t row_base) {
            ++n_visited;
            ASSERT_EQ(row_base + table.inner_offsets()[0], expected[mid * table.row_length()]) << name;
        });
        ASSERT_EQ(n_visited, 1) << name;
    }
    // Batch limit: n_batches = 1 visits only the first batch
    if (dims[1] > 1) {
        ASSERT_EQ(visit_all(buffer_offset_table(formula, 1)), expected_first_batch) << name;
    }
}

class debug_buffer_inspect_offset_test : public testing::TestWithParam<inspect_layout_param> {};

TEST_P(debug_buffer_inspect_offset_test, matches_get_linear_offset) {
    const auto& p = GetParam();
    check_all_offsets(make_layout(p), param_to_string(p));
}

using PS = ov::PartialShape;
using VP = std::vector<ov::Dimension::value_type>;

INSTANTIATE_TEST_SUITE_P(smoke,
                         debug_buffer_inspect_offset_test,
                         testing::ValuesIn(std::vector<inspect_layout_param>{
                             // planar data formats
                             {PS{2, 3, 5, 7}, format::bfyx, {}, {}},
                             {PS{2, 3, 5, 7}, format::bfyx, VP{1, 2, 3, 4}, VP{4, 3, 2, 1}},
                             {PS{1, 7, 96}, format::bfyx, VP{0, 0, 32}, VP{0, 0, 0}},  // 3D split view (x == 1)
                             {PS{4, 19}, format::bfyx, VP{0, 5}, VP{0, 2}},            // 2D (y == x == 1)
                             {PS{2, 3, 4, 5, 6}, format::bfzyx, VP{0, 1, 1, 0, 2}, VP{1, 0, 2, 1, 0}},
                             {PS{2, 3, 2, 3, 4, 5}, format::bfwzyx, VP{0, 0, 1, 0, 0, 1}, VP{0, 1, 0, 1, 0, 0}},
                             {PS{2, 5, 3, 4}, format::byxf, VP{0, 1, 1, 0}, VP{0, 2, 0, 1}},
                             {PS{2, 5, 3, 4}, format::yxfb, VP{1, 0, 0, 2}, VP{0, 1, 1, 0}},
                             // blocked data formats
                             {PS{2, 35, 5, 6}, format::b_fs_yx_fsv16, VP{0, 0, 1, 2}, VP{0, 0, 2, 1}},
                             {PS{2, 35, 5, 6}, format::b_fs_yx_fsv16, VP{0, 16, 0, 0}, VP{0, 13, 0, 0}},
                             {PS{2, 35, 5, 6}, format::b_fs_yx_fsv32, VP{0, 32, 1, 0}, VP{0, 0, 0, 3}},
                             {PS{2, 21, 3, 4, 5}, format::b_fs_zyx_fsv16, VP{0, 0, 1, 0, 1}, VP{0, 0, 0, 2, 0}},
                             {PS{17, 33, 2, 3}, format::bs_fs_yx_bsv16_fsv16, VP{0, 0, 1, 1}, VP{0, 0, 1, 0}},
                             {PS{3, 70, 3, 5}, format::fs_b_yx_fsv32, VP{0, 0, 1, 2}, VP{0, 0, 2, 1}},
                         }));

TEST(debug_buffer_inspect, unsupported_layouts_are_rejected) {
    const std::vector<layout> layouts = {
        layout(PS{37, 40, 2, 3}, data_types::i8, format::os_is_yx_isa8_osv8_isv4),  // special offset rule
        layout(PS{1, 4, 8, 8}, data_types::u8, format::image_2d_rgba),
        layout(PS{1, 3, 8, 8}, data_types::f16, format::winograd_2x3_s1_data),
        // lower padding of a blocked dim not aligned to the block size
        layout(PS{1, 35, 5, 6}, data_types::f16, format::b_fs_yx_fsv16, padding(VP{0, 3, 0, 0}, VP{0, 0, 0, 0})),
        // dynamic shape without upper bound
        layout(PS{ov::Dimension::dynamic(), 3, 4, 5}, data_types::f16, format::bfyx),
        // dims other than g, b, f, w, z, y, x
        layout(PS{2, 3, 2, 2, 2, 2, 2}, data_types::f16, format::bfuwzyx),
    };
    for (const auto& l : layouts) {
        EXPECT_FALSE(buffer_offset_formula::from_layout(l).has_value()) << l.to_short_string();
    }
}

// Every format: a formula built by from_layout() matches layout::get_linear_offset() for every element. from_layout()
// does not throw where layout::get_linear_offset() works, so the caller needs no exception handling.
TEST(debug_buffer_inspect, all_formats_match_get_linear_offset) {
    // Odd sizes cross the block boundaries. The second shape has dims of size 1.
    const std::vector<std::vector<ov::Dimension::value_type>> shapes = {{35, 19, 3, 2, 2, 2, 3, 2}, {1, 19, 1, 3, 1, 2, 1, 2}};
    size_t n_checked = 0;
    for (int i = 0; i < static_cast<int>(format::format_num); ++i) {
        const format fmt(static_cast<format::type>(i));
        const size_t rank = fmt.dimension();
        for (const auto& sizes : shapes) {
            // 0: no padding, 1: lower padding aligned to the block sizes and upper padding,
            // 2: lower padding of 1 (not representable for blocked dims)
            for (int pad_kind = 0; pad_kind < 3; ++pad_kind) {
                std::vector<ov::Dimension> dims;
                VP lower;
                VP upper;
                for (size_t r = 0; r < rank; ++r) {
                    dims.emplace_back(sizes[r]);
                    lower.push_back(pad_kind == 1 ? 64 : (pad_kind == 2 ? 1 : 0));
                    upper.push_back(pad_kind == 1 ? static_cast<ov::Dimension::value_type>(r % 3 + 1) : 0);
                }
                const layout l(PS(dims), data_types::f16, fmt, padding(lower, upper));
                const std::string name = fmt.to_string() + " " + l.get_partial_shape().to_string() + " pad_kind " + std::to_string(pad_kind);
                try {
                    (void)l.get_linear_offset();
                } catch (const std::exception&) {
                    continue;  // not supported by layout::get_linear_offset() either (e.g. 2D blocked formats)
                }
                if (!buffer_offset_formula::from_layout(l).has_value()) {
                    continue;
                }
                check_all_offsets(l, name);
                if (HasFatalFailure()) {
                    return;
                }
                ++n_checked;
            }
        }
    }
    EXPECT_GT(n_checked, 0u);
}

// Offset tables above the memory bound are not built: the table is not valid and the caller falls back to the get_linear_offset() based loop
TEST(debug_buffer_inspect, table_memory_is_bounded) {
    const layout l(PS{1, 3, 5, 7}, data_types::f32, format::bfyx, padding(VP{0, 0, 1, 1}, VP{0, 0, 1, 1}));
    const auto formula_opt = buffer_offset_formula::from_layout(l);
    ASSERT_TRUE(formula_opt.has_value());
    const auto& formula = *formula_opt;
    // 15 table entries (3 + 5 + 7) are needed
    ASSERT_FALSE(buffer_offset_table(formula, formula.dim(buffer_offset_formula::dim_b), 14 * 8).valid());
    ASSERT_TRUE(buffer_offset_table(formula, formula.dim(buffer_offset_formula::dim_b), 15 * 8).valid());
}

// ---- GPU statistics kernel: equality with the CPU reference ----

template <class T>
constexpr bool is_float_element() {
    return std::is_same_v<T, float> || std::is_same_v<T, ov::float16> || std::is_same_v<T, ov::bfloat16>;
}

// denormal: values in the denormal range of the type (f16: of f16; f32 / bf16: of f32), so that a denormal flush of the
// kernel would change the min/max
enum class gpu_fill { normal, relu_signed_zero, nonpositive_signed_zero, nan_then_inf, denormal };

template <class T>
T garbage_value(size_t i) {
    if constexpr (std::is_same_v<T, int8_t>) {
        return static_cast<T>(i % 2 == 0 ? 127 : -128);
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        return static_cast<T>(255);
    } else {
        return static_cast<T>(i % 2 == 0 ? std::numeric_limits<float>::quiet_NaN() : -std::numeric_limits<float>::infinity());
    }
}

template <class T>
T make_value(float v) {
    if constexpr (std::is_same_v<T, int8_t>) {
        return static_cast<T>(std::max(-128.0F, std::min(127.0F, std::round(v))));
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        return static_cast<T>(std::max(0.0F, std::min(255.0F, std::round(std::abs(v)))));
    } else {
        return static_cast<T>(v);
    }
}

// Sequential packed reference in memory order
template <class T>
buffer_range_result packed_stats(const T* data, size_t count) {
    buffer_range_accum acc;
    const int64_t total = static_cast<int64_t>(count);
    for (int64_t i = 0; i < total; ++i) {
        const float v = static_cast<float>(data[i]);
        if (!acc.add(v) && acc.bad_index < 0) {
            acc.bad_index = i;
            acc.bad_is_inf = std::isinf(v);
        }
    }
    buffer_range_result r;
    acc.to_result(r);
    r.count = total;
    return r;
}

// Sequential logical order reference using buffer_offset_table
template <class T>
buffer_range_result logical_order_stats(const T* data, const buffer_offset_formula& formula) {
    buffer_offset_table table(formula, formula.dim(buffer_offset_formula::dim_b));
    buffer_range_accum acc;
    const int64_t row_length = table.row_length();
    const int64_t* inner = table.inner_offsets();
    int64_t order_index = 0;
    table.for_rows(0, table.rows(), [&](int64_t row_base) {
        const T* row_ptr = data + row_base;
        for (int64_t i = 0; i < row_length; ++i, ++order_index) {
            const float v = static_cast<float>(row_ptr[inner[i]]);
            if (!acc.add(v) && acc.bad_index < 0) {
                acc.bad_index = order_index;
                acc.bad_is_inf = std::isinf(v);
            }
        }
    });
    buffer_range_result r;
    acc.to_result(r);
    r.count = order_index;
    return r;
}

// Naive logical order reference (get_linear_offset per element)
template <class T>
buffer_range_result naive_logical_order_stats(const T* data, const layout& l) {
    buffer_range_accum acc;
    const auto t = l.get_tensor();
    int64_t order_index = 0;
    for (int64_t g = 0; g < t.group[0]; ++g)
        for (int64_t b = 0; b < t.batch[0]; ++b)
            for (int64_t f = 0; f < t.feature[0]; ++f)
                for (int64_t w = 0; w < t.spatial[3]; ++w)
                    for (int64_t z = 0; z < t.spatial[2]; ++z)
                        for (int64_t y = 0; y < t.spatial[1]; ++y)
                            for (int64_t x = 0; x < t.spatial[0]; ++x, ++order_index) {
                                const float v = static_cast<float>(data[l.get_linear_offset(tensor(group(g), batch(b), feature(f), spatial(x, y, z, w)))]);
                                if (!acc.add(v) && acc.bad_index < 0) {
                                    acc.bad_index = order_index;
                                    acc.bad_is_inf = std::isinf(v);
                                }
                            }
    buffer_range_result r;
    acc.to_result(r);
    r.count = order_index;
    return r;
}

void expect_results_match(const buffer_range_result& ref, const buffer_range_result& other, const std::string& name) {
    ASSERT_EQ(other.count, ref.count) << name;
    ASSERT_EQ(other.bad_index, ref.bad_index) << name;
    ASSERT_EQ(other.inf_count, ref.inf_count) << name;
    ASSERT_EQ(other.nan_count, ref.nan_count) << name;
    if (ref.bad_index >= 0) {
        ASSERT_EQ(other.bad_is_inf, ref.bad_is_inf) << name;
        return;
    }
    ASSERT_EQ(to_bits(other.val_min), to_bits(ref.val_min)) << name << " min " << other.val_min << " vs " << ref.val_min;
    ASSERT_EQ(to_bits(other.val_max), to_bits(ref.val_max)) << name << " max " << other.val_max << " vs " << ref.val_max;
}

std::vector<allocation_type> test_allocation_types(engine& eng) {
    std::vector<allocation_type> types;
    for (auto t : {allocation_type::usm_device, allocation_type::usm_host, allocation_type::cl_mem}) {
        if (eng.supports_allocation(t)) {
            types.push_back(t);
        }
    }
    return types;
}

template <class T>
void run_gpu_case(buffer_inspect_gpu_context& ctx, const layout& l_any, gpu_fill mode, uint32_t seed, bool check_naive = true) {
    auto& eng = get_test_engine();
    auto& strm = get_test_stream();
    layout typed = l_any;
    typed.data_type = ov::element::from<T>();
    const std::string name = typed.to_short_string() + " mode " + std::to_string(static_cast<int>(mode)) + " seed " + std::to_string(seed);

    const size_t linear = typed.get_linear_size();
    std::vector<T> data(std::max<size_t>(linear, 1));
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = garbage_value<T>(i);
    }
    // valid element offsets in logical order
    std::vector<int64_t> offsets;
    const auto formula_opt = buffer_offset_formula::from_layout(typed);
    ASSERT_TRUE(formula_opt.has_value()) << name;
    const auto& formula = *formula_opt;
    {
        buffer_offset_table table(formula, formula.dim(buffer_offset_formula::dim_b));
        offsets.reserve(static_cast<size_t>(formula.num_logical_elems()));
        table.for_rows(0, table.rows(), [&](int64_t base) {
            for (int64_t i = 0; i < table.row_length(); ++i) {
                offsets.push_back(base + table.inner_offsets()[i]);
            }
        });
    }
    std::mt19937 gen(seed);
    std::normal_distribution<float> normal(0.0F, 10.0F);
    std::bernoulli_distribution coin(0.5);
    for (auto off : offsets) {
        float v = normal(gen);
        switch (mode) {
        case gpu_fill::relu_signed_zero:
            v = v > 0.0F ? v : (coin(gen) ? 0.0F : -0.0F);
            break;
        case gpu_fill::nonpositive_signed_zero:
            v = v < 0.0F ? v : (coin(gen) ? 0.0F : -0.0F);
            break;
        case gpu_fill::denormal:
            v *= std::is_same_v<T, ov::float16> ? 1e-6F : 1e-40F;
            break;
        default:
            break;
        }
        data[off] = make_value<T>(v);
    }
    constexpr bool is_float = is_float_element<T>();
    if (is_float && !offsets.empty() && mode == gpu_fill::nan_then_inf) {
        std::uniform_int_distribution<size_t> pos(0, offsets.size() - 1);
        for (int k = 0; k < 7; ++k) {
            data[offsets[pos(gen)]] = static_cast<T>(k % 2 == 0 ? std::numeric_limits<float>::quiet_NaN() : -std::numeric_limits<float>::infinity());
        }
    }

    for (auto alloc : test_allocation_types(eng)) {
        const std::string case_name = name + " alloc " + std::to_string(static_cast<int>(alloc));
        auto mem = eng.allocate_memory(typed, alloc, false);
        if (linear > 0) {
            mem->copy_from(strm, data.data(), 0, 0, linear * sizeof(T), true);
        }
        const bool packed = !mem->is_memory_reset_needed(typed);
        buffer_range_result ref;
        buffer_range_result gpu;
        std::string reason;
        if (packed) {
            ref = packed_stats(data.data(), typed.count());
            ASSERT_TRUE(ctx.run(mem, strm, nullptr, static_cast<int64_t>(typed.count()), gpu, reason)) << case_name << " " << reason;
        } else {
            ref = logical_order_stats(data.data(), formula);
            ASSERT_TRUE(ctx.run(mem, strm, &formula, 0, gpu, reason)) << case_name << " " << reason;
            if (check_naive) {
                auto naive = naive_logical_order_stats(data.data(), typed);
                expect_results_match(naive, ref, case_name + " (logical_order_stats vs naive)");
            }
        }
        if (mode == gpu_fill::denormal && !std::is_same_v<T, ov::float16> && ref.count > 0) {
            ASSERT_TRUE(std::fpclassify(ref.val_min) == FP_SUBNORMAL || std::fpclassify(ref.val_max) == FP_SUBNORMAL) << case_name << " no denormal min/max";
        }
        expect_results_match(ref, gpu, case_name);
    }
}

std::vector<layout> gpu_test_layouts() {
    return {
        layout(PS{1, 1, 1, 1}, data_types::f32, format::bfyx, padding(VP{0, 0, 1, 1}, VP{0, 0, 1, 1})),     // single element, padded
        layout(PS{2, 35, 40, 50}, data_types::f32, format::bfyx, padding(VP{0, 1, 2, 3}, VP{1, 0, 1, 2})),  // many work-groups
        layout(PS{2, 35, 40, 50}, data_types::f32, format::bfyx),                                           // many work-groups, packed
        layout(PS{1, 70, 33, 31}, data_types::f32, format::b_fs_yx_fsv16, padding(VP{0, 16, 1, 1}, VP{0, 0, 1, 1})),
        layout(PS{1, 3, 5, 6}, data_types::f32, format::b_fs_yx_fsv32),  // odd channels, mostly block fill
        layout(PS{33, 40, 7, 9}, data_types::f32, format::bs_fs_yx_bsv32_fsv16),
        layout(PS{1, 2, 3, 4, 5, 6}, data_types::f32, format::bfwzyx, padding(VP{0, 0, 1, 0, 0, 1}, VP{0, 0, 0, 1, 0, 0})),
        layout(PS{1, 64, 2000}, data_types::f32, format::bfyx, padding(VP{0, 0, 0}, VP{0, 0, 48})),  // 3D, x == 1
        layout(PS{40, 20, 3, 3}, data_types::f32, format::os_is_yx_osa4_isa8_osv8_isv4),             // blocked weights (packed path)
    };
}

template <class T>
void run_gpu_layout_suite(buffer_inspect_gpu_context& ctx) {
    for (const auto& l : gpu_test_layouts()) {
        for (auto mode : {gpu_fill::normal, gpu_fill::relu_signed_zero, gpu_fill::nonpositive_signed_zero, gpu_fill::nan_then_inf, gpu_fill::denormal}) {
            if (!is_float_element<T>() && (mode == gpu_fill::nan_then_inf || mode == gpu_fill::denormal)) {
                continue;
            }
            run_gpu_case<T>(ctx, l, mode, 1, std::is_same_v<T, float>);  // naive logical order check only for f32 (slow)
            if (::testing::Test::HasFatalFailure()) {
                return;
            }
        }
    }
}

// The GPU statistics kernel runs only on OpenCL (run() rejects the other runtimes)
class debug_buffer_inspect_gpu : public ::testing::Test {
protected:
    void SetUp() override {
        if (get_test_engine().runtime_type() != runtime_types::ocl) {
            GTEST_SKIP() << "GPU statistics kernel is not yet validated on Level Zero / SYCL";
        }
    }
};

TEST_F(debug_buffer_inspect_gpu, matches_host_f32) {
    buffer_inspect_gpu_context ctx(get_test_engine(), false);
    run_gpu_layout_suite<float>(ctx);
}

TEST_F(debug_buffer_inspect_gpu, matches_host_f16) {
    buffer_inspect_gpu_context ctx(get_test_engine(), false);
    run_gpu_layout_suite<ov::float16>(ctx);
}

TEST_F(debug_buffer_inspect_gpu, matches_host_bf16) {
    buffer_inspect_gpu_context ctx(get_test_engine(), false);
    run_gpu_layout_suite<ov::bfloat16>(ctx);
}

TEST_F(debug_buffer_inspect_gpu, matches_host_i8) {
    buffer_inspect_gpu_context ctx(get_test_engine(), false);
    run_gpu_layout_suite<int8_t>(ctx);
}

TEST_F(debug_buffer_inspect_gpu, matches_host_u8) {
    buffer_inspect_gpu_context ctx(get_test_engine(), false);
    run_gpu_layout_suite<uint8_t>(ctx);
}

// Not packed (x padding), 16.8M elements: the number of work-groups is capped at the maximum, so every work-item
// enumerates many elements (term steps with carries across rows)
TEST_F(debug_buffer_inspect_gpu, not_packed_max_groups_many_elems_per_item) {
    buffer_inspect_gpu_context ctx(get_test_engine(), false);
    run_gpu_case<ov::float16>(ctx,
                              layout(PS{1, 1, 4100, 4100}, data_types::f16, format::bfyx, padding(VP{0, 0, 0, 0}, VP{0, 0, 0, 3})),
                              gpu_fill::nan_then_inf,
                              12,
                              false);
}

// Defensive paths of run(): validate_data_range() never passes an empty buffer or an unsupported data type
TEST_F(debug_buffer_inspect_gpu, defensive_empty_and_unsupported_type) {
    auto& eng = get_test_engine();
    buffer_inspect_gpu_context ctx(eng, false);
    buffer_range_result res;
    std::string reason;
    auto mem = eng.allocate_memory(layout(PS{1, 4, 4, 4}, data_types::f16, format::bfyx), false);
    ASSERT_TRUE(ctx.run(mem, get_test_stream(), nullptr, 0, res, reason)) << reason;
    ASSERT_EQ(res.count, 0);
    ASSERT_EQ(res.bad_index, -1);
    auto mem_i32 = eng.allocate_memory(layout(PS{1, 4, 4, 4}, data_types::i32, format::bfyx), false);
    ASSERT_FALSE(ctx.run(mem_i32, get_test_stream(), nullptr, 64, res, reason));
    ASSERT_FALSE(reason.empty());
}

TEST(debug_buffer_inspect, error_suffix_format) {
    buffer_range_result r;
    r.inf_count = 3;
    r.nan_count = 1;
    r.bad_index = 12;
    ASSERT_EQ(buffer_inspect_error_suffix(r), " (inf 3, nan 1, first at index 12)");
}

// ---- text formatting: byte equality with the legacy iostream path ----

std::string legacy_fixed6(float v) {
    std::stringstream ss;
    ss << std::fixed << std::setprecision(6) << v << std::endl;
    return ss.str();
}

std::string new_fixed6(float v) {
    char buf[buffer_inspect_fixed6_max_chars];
    char* end = buffer_inspect_format_fixed6(buf, v);
    return std::string(buf, end);
}

TEST(debug_buffer_inspect, format_matches_ostream) {
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (float v : {0.0F,
                    -0.0F,
                    inf,
                    -inf,
                    qnan,
                    -qnan,
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::lowest(),
                    std::numeric_limits<float>::denorm_min(),
                    -1.0F,
                    0.5e-6F,
                    -0.5e-6F,
                    1.5e-6F,
                    2.675F,
                    123456.789F,
                    16777217.0F,
                    -1e20F,
                    65504.0F}) {
        ASSERT_EQ(new_fixed6(v), legacy_fixed6(v)) << "bits 0x" << std::hex << to_bits(v);
    }
    for (int v : {0, 7, -8, std::numeric_limits<int>::max(), std::numeric_limits<int>::min()}) {
        std::stringstream ss;
        ss << std::fixed << std::setprecision(6) << v << std::endl;
        char buf[buffer_inspect_fixed6_max_chars];
        ASSERT_EQ(std::string(buf, buffer_inspect_format_int(buf, v)), ss.str()) << v;
    }
}

}  // namespace

#endif  // GPU_DEBUG_CONFIG
