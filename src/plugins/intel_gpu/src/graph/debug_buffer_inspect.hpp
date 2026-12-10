// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#ifdef GPU_DEBUG_CONFIG

#    include <cmath>
#    include <cstddef>
#    include <cstdint>
#    include <limits>
#    include <optional>
#    include <string>
#    include <vector>

namespace cldnn {

struct layout;

/// @brief Represents a formula that maps a logical coordinate (g, b, f, w, z, y, x) to the element offset in the
///        buffer, i.e. data[offset] is the element (padding and blocked formats included).
///
/// The formula:
///     offset(coord) = base() + term(0) + term(1) + ... + term(num_terms() - 1)
///     coord:       the logical coordinate {g, b, f, w, z, y, x} of an element (0 <= coord[d] < dim(d)).
///     dim(d):      the logical size of dim d (cldnn::layout::get_tensor()).
///     base():      the offset of coord = {0, ..., 0} in the buffer. It includes the lower padding of the layout.
///     num_terms(): the number of memory axes that the offset depends on. Only dims with size > 1 are counted, and
///                  a blocked dim is counted once per memory axis.
///                  e.g. bfyx 1x3x4x5: 3 (f, y, x), b_fs_yx_fsv16 1x20x2x3: 4 (f / 16, y, x, f % 16)
///     term(t):     ((coord[T.dim_idx] / T.divisor) % T.modulo) * T.pitch, where T = terms()[t]. If T.modulo == 0,
///                  the "% T.modulo" part is omitted.
///     divisor, modulo: split a blocked dim into its memory axes. e.g. b_fs_yx_fsv16 splits f into blocks of 16:
///                  the term of the block index has divisor = 16, modulo = 0 (f / 16), the term of the position in
///                  the block has divisor = 1, modulo = 16 (f % 16). With several block levels, divisor is the
///                  product of the block sizes inside the axis. For a dim without blocks, divisor = 1 and modulo = 0.
///     pitch:       the offset difference between two neighbors on this axis. It is the pitch of the next inner
///                  axis multiplied by the buffer size of that axis (padding and block alignment included). The
///                  innermost axis has pitch 1.
///
/// The logical order index of an element is the row-major index of coord over dim(0) .. dim(n_logical_dims - 1)
/// (x innermost).
///
/// e.g. b_fs_yx_fsv16 of b = 1, f = 20, y = 2, x = 3 without padding.
///      f is split into blocks of 16 (f is aligned up to 32). The buffer is ordered as [f / 16][y][x][f % 16].
///      base() = 0, and the formula has 4 terms (b has no term, because its size is 1):
///          t  dim_idx  divisor  modulo  pitch  term(t)
///          0  f        16       0       96     (f / 16) * 96   block index            (96 = 48 * 2 (y size))
///          1  y        1        0       48     y * 48                                 (48 = 16 * 3 (x size))
///          2  x        1        0       16     x * 16                                 (16 = 1 * 16 (block size))
///          3  f        1        16      1      (f % 16) * 1    position in the block  (innermost)
///      offset(f = 17, y = 1, x = 2) = 0 + 1 * 96 + 1 * 48 + 2 * 16 + 1 * 1 = 177
class buffer_offset_formula {
public:
    static constexpr int32_t max_terms = 16;
    static constexpr int32_t n_logical_dims = 7;  // g, b, f, w, z, y, x

    enum : int32_t { dim_g = 0, dim_b = 1, dim_f = 2, dim_w = 3, dim_z = 4, dim_y = 5, dim_x = 6 };

    struct term {
        int32_t dim_idx = 0;
        int64_t divisor = 1;
        int64_t modulo = 0;
        int64_t pitch = 0;
    };

    /// @brief Builds the formula of @p l.
    /// @return std::nullopt if the layout cannot be represented (image/winograd formats, weight formats with special
    ///         offset rules, dynamic shape without upper bound, too many terms, lower padding not aligned to the block
    ///         size of a blocked dim, ...). The caller must then use layout::get_linear_offset() based iteration.
    static std::optional<buffer_offset_formula> from_layout(const layout& l);

    int64_t dim(int32_t d) const {
        return m_dims[d];
    }
    int64_t base() const {
        return m_base;
    }
    int32_t num_terms() const {
        return m_n_terms;
    }
    /// terms()[0 .. num_terms() - 1]
    const term* terms() const {
        return m_terms;
    }

    int64_t num_logical_elems() const {
        int64_t n = 1;
        for (int32_t d = 0; d < n_logical_dims; ++d) {
            n *= m_dims[d];
        }
        return n;
    }

    /// @brief Evaluates the formula: returns offset(coord) of @p coord = {g, b, f, w, z, y, x}.
    /// Reference only (used by the tests); the production paths use buffer_offset_table or the GPU kernel.
    int64_t offset_of(const int64_t* coord) const {
        int64_t offset = m_base;
        for (int32_t t = 0; t < m_n_terms; ++t) {
            const auto& term = m_terms[t];
            int64_t v = coord[term.dim_idx] / term.divisor;
            if (term.modulo != 0) {
                v %= term.modulo;
            }
            offset += v * term.pitch;
        }
        return offset;
    }

private:
    buffer_offset_formula() = default;  // created only by from_layout()

    int32_t m_n_terms = 0;
    int64_t m_dims[n_logical_dims] = {};
    int64_t m_base = 0;
    term m_terms[max_terms] = {};
};

/// @brief Per-dim offset tables built from buffer_offset_formula, used to visit the elements in logical order.
///
/// table[d][i] is the sum of the terms of dim d at coord[d] = i, so offset(coord) = base + sum_d table[d][coord[d]].
/// The tables are built once, and the visit needs only one add per element.
/// The visit goes row by row (for_rows()) over the non-trivial dims (size > 1). A row runs along the innermost
/// non-trivial dim (e.g. y if x == 1), and the outer non-trivial dims select the row.
/// The loop size of b is @p n_batches instead of the batch size of the formula (the dump batch limit).
/// The tables hold one int64 per index of each non-trivial dim. If they would exceed @p max_table_bytes or cannot be
/// allocated, valid() is false and the caller must use layout::get_linear_offset() based iteration.
class buffer_offset_table {
public:
    /// Default upper bound of the table memory of one buffer_offset_table
    static constexpr size_t default_max_table_bytes = size_t{32} * 1024 * 1024;

    buffer_offset_table(const buffer_offset_formula& formula, int64_t n_batches, size_t max_table_bytes = default_max_table_bytes) noexcept;
    buffer_offset_table(const buffer_offset_table&) = delete;
    buffer_offset_table& operator=(const buffer_offset_table&) = delete;

    /// false: the tables were not built, no other member may be used
    bool valid() const {
        return m_valid;
    }

    int64_t rows() const {
        return m_rows;
    }
    int64_t row_length() const {
        return m_row_length;
    }
    /// Offset of element i of a row relative to the row base offset. Size: row_length().
    const int64_t* inner_offsets() const {
        return m_inner_offsets;
    }

    /// Visits rows [row_begin, row_end) in logical order and calls visit_row(row_base) for each row.
    /// Element i of the row is at offset row_base + inner_offsets()[i].
    /// e.g. table.for_rows(0, table.rows(), [&](int64_t row_base) {
    ///          for (int64_t i = 0; i < table.row_length(); ++i)
    ///              use(data[row_base + table.inner_offsets()[i]]);
    ///      });
    template <class VisitRow>
    void for_rows(int64_t row_begin, int64_t row_end, VisitRow&& visit_row) const {
        if (row_begin >= row_end) {
            return;
        }
        const int32_t n_outer = m_n_loop_dims - 1;
        int64_t loop_coord[buffer_offset_formula::n_logical_dims] = {};
        int64_t r = row_begin;
        for (int32_t k = n_outer - 1; k >= 0; --k) {
            loop_coord[k] = r % m_loop_size[k];
            r /= m_loop_size[k];
        }
        for (int64_t row = row_begin; row < row_end; ++row) {
            int64_t row_base = m_base;
            for (int32_t k = 0; k < n_outer; ++k) {
                row_base += m_loop_table[k][loop_coord[k]];
            }
            visit_row(row_base);
            for (int32_t k = n_outer - 1; k >= 0; --k) {
                if (++loop_coord[k] < m_loop_size[k]) {
                    break;
                }
                loop_coord[k] = 0;
            }
        }
    }

private:
    bool m_valid = false;
    int32_t m_n_loop_dims = 0;                                        // >= 1 (a dummy dim of size 1 is used for single element tensors)
    int64_t m_loop_size[buffer_offset_formula::n_logical_dims] = {};  // size of each loop level
    const int64_t* m_loop_table[buffer_offset_formula::n_logical_dims] = {};
    int64_t m_base = 0;
    int64_t m_rows = 1;
    int64_t m_row_length = 1;
    const int64_t* m_inner_offsets = nullptr;
    std::vector<int64_t> m_tables[buffer_offset_formula::n_logical_dims];  // indexed by logical dim
};

// ---- Buffer range statistics (OV_GPU_VALIDATE_OUTPUT_BUFFER) ----

struct buffer_range_result {
    float val_min = std::numeric_limits<float>::max();     // over finite elements
    float val_max = std::numeric_limits<float>::lowest();  // over finite elements
    int64_t count = 0;                                     // number of inspected elements
    int64_t bad_index = -1;                                // index of the reported inf/nan (-1: none). Packed: memory index, otherwise logical order index
    bool bad_is_inf = false;
    int64_t inf_count = 0;
    int64_t nan_count = 0;
};

// +0 and -0 compare equal, and fmin/fmax of the GPU path may return either, so every path reports a zero min/max as +0.
inline void report_zero_min_max_as_positive(buffer_range_result& res) {
    if (res.val_min == 0.0F) {
        res.val_min = 0.0F;
    }
    if (res.val_max == 0.0F) {
        res.val_max = 0.0F;
    }
}

// Accumulator of the host reductions. min/max use strict comparisons (same as the legacy sequential loop).
struct buffer_range_accum {
    float val_min = std::numeric_limits<float>::max();
    float val_max = std::numeric_limits<float>::lowest();
    int64_t bad_index = -1;
    bool bad_is_inf = false;
    int64_t inf_count = 0;
    int64_t nan_count = 0;

    // Returns true if val is finite (accumulated), false for inf/nan (counted only)
    bool add(float val) {
        if (std::isnan(val)) {
            ++nan_count;
            return false;
        }
        if (std::isinf(val)) {
            ++inf_count;
            return false;
        }
        if (val > val_max) {
            val_max = val;
        }
        if (val < val_min) {
            val_min = val;
        }
        return true;
    }
    void to_result(buffer_range_result& res) const {
        res.val_min = val_min;
        res.val_max = val_max;
        res.bad_index = bad_index;
        res.bad_is_inf = bad_is_inf;
        res.inf_count = inf_count;
        res.nan_count = nan_count;
        report_zero_min_max_as_positive(res);
    }
};

/// @brief Counts appended to the ERROR line: " (inf I, nan N, first at index K)".
std::string buffer_inspect_error_suffix(const buffer_range_result& r);

/// @brief Max number of chars written by buffer_inspect_format_fixed6() for one value (including '\n').
constexpr size_t buffer_inspect_fixed6_max_chars = 64;

/// @brief Writes @p v followed by '\n' to @p first, byte-identical to `os << std::fixed << std::setprecision(6) << v << std::endl`
///        (classic locale), including inf, -inf, nan, -nan and -0. @p first must have room for buffer_inspect_fixed6_max_chars chars.
/// @return pointer past the last written char.
char* buffer_inspect_format_fixed6(char* first, float v);

/// @brief Writes @p v followed by '\n', byte-identical to `os << v << std::endl` for an int.
char* buffer_inspect_format_int(char* first, int v);

}  // namespace cldnn

#endif  // GPU_DEBUG_CONFIG
