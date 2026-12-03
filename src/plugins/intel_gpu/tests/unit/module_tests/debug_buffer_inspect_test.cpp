// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

#ifdef GPU_DEBUG_CONFIG

#    include <cstring>
#    include <iomanip>
#    include <limits>
#    include <sstream>

#    include "debug_buffer_inspect.hpp"
#    include "intel_gpu/runtime/layout.hpp"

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
