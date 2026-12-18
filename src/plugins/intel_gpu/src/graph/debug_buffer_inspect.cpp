// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "debug_buffer_inspect.hpp"

#ifdef GPU_DEBUG_CONFIG

#    include <algorithm>
#    include <charconv>
#    include <cmath>
#    include <cstdio>
#    include <cstring>
#    include <iomanip>
#    include <sstream>

#    include "intel_gpu/runtime/layout.hpp"

namespace cldnn {

namespace {

// Formats whose offset calculation in tensor::get_linear_offset() has special (non block-based) rules.
bool has_special_offset_rule(const format& fmt) {
    switch (fmt.value) {
    case format::os_is_yx_isa8_osv8_isv4:
    case format::os_is_yx_isa8_osv16_isv4:
    case format::gs_oi_yxs_gsv4_yxsv4:
    case format::gs_oi_yxs_gsv16_yxsv4:
    case format::gs_oi_yxs_gsv32_yxsv4:
    case format::os_iyx_osv32__ai32:
    case format::iy_xs_os_xsv2_osv8__ao32:
    case format::iy_xs_os_xsv2_osv16__ao32:
    case format::i_yxs_os_yxsv2_osv16:
    case format::gi_yxs_os_yxsv2_osv16:
    case format::giy_xs_os_xsv2_osv8__ao32:
    case format::giy_xs_os_xsv2_osv16__ao32:
        return true;
    default:
        return false;
    }
}

tensor make_tensor(const int64_t* coord) {
    using vt = tensor::value_type;
    return tensor(group(static_cast<vt>(coord[buffer_offset_formula::dim_g])),
                  batch(static_cast<vt>(coord[buffer_offset_formula::dim_b])),
                  feature(static_cast<vt>(coord[buffer_offset_formula::dim_f])),
                  spatial(static_cast<vt>(coord[buffer_offset_formula::dim_x]),
                          static_cast<vt>(coord[buffer_offset_formula::dim_y]),
                          static_cast<vt>(coord[buffer_offset_formula::dim_z]),
                          static_cast<vt>(coord[buffer_offset_formula::dim_w])));
}

}  // namespace

std::optional<buffer_offset_formula> buffer_offset_formula::from_layout(const layout& l) {
    buffer_offset_formula formula;
    const auto& fmt = l.format;
    // Reject the layouts whose offset cannot be expressed by the block rules only
    if (fmt == format::any || format::is_image_2d(fmt) || format::is_winograd(fmt) || has_special_offset_rule(fmt)) {
        return std::nullopt;
    }
    // Reject dynamic shapes without an upper bound
    if (l.is_dynamic() && !l.has_upper_bound()) {
        return std::nullopt;
    }

    // Get the sizes and padding as tensors, like layout::get_linear_offset()
    const size_t ndim = fmt.dimension();
    auto default_fmt = format::get_default_format(ndim, format::is_weights_format(fmt), format::is_grouped(fmt));
    std::vector<tensor::value_type> lower_sizes(l.data_padding._lower_size.begin(), l.data_padding._lower_size.begin() + ndim);
    std::vector<tensor::value_type> upper_sizes(l.data_padding._upper_size.begin(), l.data_padding._upper_size.begin() + ndim);
    const tensor l_padd(default_fmt, lower_sizes, 0);
    const tensor u_padd(default_fmt, upper_sizes, 0);
    const tensor t = l.get_tensor();

    // Logical sizes {g, b, f, w, z, y, x}
    formula.m_dims[dim_g] = t.group[0];
    formula.m_dims[dim_b] = t.batch[0];
    formula.m_dims[dim_f] = t.feature[0];
    formula.m_dims[dim_w] = t.spatial[3];
    formula.m_dims[dim_z] = t.spatial[2];
    formula.m_dims[dim_y] = t.spatial[1];
    formula.m_dims[dim_x] = t.spatial[0];
    for (int32_t d = 0; d < n_logical_dims; ++d) {
        if (formula.m_dims[d] < 0) {
            return std::nullopt;
        }
    }

    // Padded sizes in the memory order of the format
    tensor t_nonzero = t;
    for (auto& d : t_nonzero.raw) {
        if (d == 0) {
            d = 1;
        }
    }
    const tensor padded = t_nonzero + l_padd + u_padd;
    const auto padded_sizes = padded.sizes(fmt);
    const auto lower_pad = l_padd.sizes(fmt);
    const size_t n0 = padded_sizes.size();

    // Find the logical dim at each position of the memory order
    std::vector<int32_t> pos_dim(n0, -1);
    for (int32_t d = 0; d < n_logical_dims; ++d) {
        int64_t probe_coord[n_logical_dims] = {};
        probe_coord[d] = 2;
        const auto probe = make_tensor(probe_coord).sizes(fmt);
        int64_t found = -1;
        for (size_t i = 0; i < probe.size(); ++i) {
            if (probe[i] == 2) {
                if (found >= 0) {
                    return std::nullopt;
                }
                found = static_cast<int64_t>(i);
            }
        }
        if (found >= 0) {
            if (pos_dim[found] != -1) {
                return std::nullopt;
            }
            pos_dim[found] = d;
        }
    }
    // Reject positions that are not g, b, f, w, z, y, x (e.g. u, v of 7D/8D formats)
    if (std::find(pos_dim.begin(), pos_dim.end(), -1) != pos_dim.end()) {
        return std::nullopt;
    }

    // Split each blocked dim into a block index axis and an in-block axis
    std::vector<int64_t> sizes(padded_sizes.begin(), padded_sizes.end());
    std::vector<int32_t> term_dim(pos_dim);
    std::vector<int64_t> term_div(n0, 1);
    std::vector<int64_t> term_mod(n0, 0);
    std::vector<int64_t> block_prod(n0, 1);
    for (const auto& block : fmt.block_sizes()) {
        const size_t e = fmt.internal_to_external(block.first);
        const int64_t bs = block.second;
        if (e >= n0 || bs <= 0) {
            return std::nullopt;
        }
        term_dim.push_back(pos_dim[e]);
        term_div.push_back(block_prod[e]);
        term_mod.push_back(bs);
        sizes.push_back(bs);
        sizes[e] = (sizes[e] + bs - 1) / bs;
        block_prod[e] *= bs;
    }
    for (size_t i = 0; i < n0; ++i) {
        term_div[i] = block_prod[i];
    }

    // Pitch of each axis: the product of the sizes of the inner axes
    std::vector<int64_t> pitch(sizes.size(), 1);
    for (size_t i = sizes.size() - 1; i > 0; --i) {
        pitch[i - 1] = pitch[i] * sizes[i];
    }

    // Lower padding goes into base. A blocked dim needs padding that is a multiple of the block size.
    for (size_t i = 0; i < n0; ++i) {
        if (lower_pad[i] < 0 || lower_pad[i] % block_prod[i] != 0) {
            return std::nullopt;
        }
        formula.m_base += (lower_pad[i] / block_prod[i]) * pitch[i];
    }

    // One term per axis, skipping dims of size <= 1
    for (size_t j = 0; j < sizes.size(); ++j) {
        if (formula.m_dims[term_dim[j]] <= 1) {
            continue;
        }
        if (formula.m_n_terms >= max_terms) {
            return std::nullopt;
        }
        auto& term = formula.m_terms[formula.m_n_terms++];
        term.dim_idx = term_dim[j];
        term.divisor = term_div[j];
        term.modulo = term_mod[j];
        term.pitch = pitch[j];
    }
    return formula;
}

buffer_offset_table::buffer_offset_table(const buffer_offset_formula& formula, int64_t n_batches, size_t max_table_bytes) noexcept : m_base(formula.base()) {
    static const int64_t zero_table[1] = {0};
    const int32_t nd = buffer_offset_formula::n_logical_dims;
    int64_t dims[nd];
    for (int32_t d = 0; d < nd; ++d) {
        dims[d] = formula.dim(d);
    }
    dims[buffer_offset_formula::dim_b] = n_batches;

    // Bound the table memory (sum of the non-trivial dims, one int64 per index). With the default bound (32MB = 4M
    // entries), a dim > 4M (e.g. a long flattened tensor) makes the table invalid: the caller then falls back to the
    // sequential per-element layout::get_linear_offset() path.
    uint64_t table_entries = 0;
    for (int32_t d = 0; d < nd; ++d) {
        if (dims[d] > 1) {
            table_entries += static_cast<uint64_t>(dims[d]);
        }
    }
    if (table_entries > max_table_bytes / sizeof(int64_t)) {
        return;
    }

    int32_t n_loop = 0;
    for (int32_t d = 0; d < nd; ++d) {
        if (dims[d] <= 1) {
            continue;
        }
        auto& table = m_tables[d];
        try {
            table.assign(static_cast<size_t>(dims[d]), 0);
        } catch (...) {
            return;  // not valid
        }
        for (int32_t t = 0; t < formula.num_terms(); ++t) {
            const auto& term = formula.terms()[t];
            if (term.dim_idx != d) {
                continue;
            }
            for (int64_t i = 0; i < dims[d]; ++i) {
                int64_t v = i / term.divisor;
                if (term.modulo != 0) {
                    v %= term.modulo;
                }
                table[i] += v * term.pitch;
            }
        }
        m_loop_size[n_loop] = dims[d];
        m_loop_table[n_loop] = table.data();
        ++n_loop;
    }

    if (n_loop == 0) {
        m_n_loop_dims = 1;
        m_loop_size[0] = 1;
        m_loop_table[0] = zero_table;
    } else {
        m_n_loop_dims = n_loop;
    }

    m_row_length = m_loop_size[m_n_loop_dims - 1];
    m_inner_offsets = m_loop_table[m_n_loop_dims - 1];
    m_rows = 1;
    for (int32_t k = 0; k < m_n_loop_dims - 1; ++k) {
        m_rows *= m_loop_size[k];
    }
    if (std::find(std::begin(dims), std::end(dims), 0) != std::end(dims)) {
        m_rows = 0;
    }
    m_valid = true;
}

char* buffer_inspect_format_fixed6(char* first, float v) {
    if (!std::isfinite(v)) {
        // Rare path: reproduce the exact (platform dependent) iostream spelling of inf/nan
        thread_local std::ostringstream oss;
        oss.str(std::string());
        oss.clear();
        oss << std::fixed << std::setprecision(6) << v;
        const auto s = oss.str();
        const size_t n = std::min(s.size(), buffer_inspect_fixed6_max_chars - 1);
        std::memcpy(first, s.data(), n);
        first[n] = '\n';
        return first + n + 1;
    }
#    if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    const auto res = std::to_chars(first, first + buffer_inspect_fixed6_max_chars - 1, v, std::chars_format::fixed, 6);
    char* end = res.ptr;
#    else
    const int n = std::snprintf(first, buffer_inspect_fixed6_max_chars - 1, "%.6f", static_cast<double>(v));
    char* end = first + std::max(n, 0);
#    endif
    *end = '\n';
    return end + 1;
}

std::string buffer_inspect_error_suffix(const buffer_range_result& r) {
    return " (inf " + std::to_string(r.inf_count) + ", nan " + std::to_string(r.nan_count) + ", first at index " + std::to_string(r.bad_index) + ")";
}

char* buffer_inspect_format_int(char* first, int v) {
    const auto res = std::to_chars(first, first + buffer_inspect_fixed6_max_chars - 1, v);
    *res.ptr = '\n';
    return res.ptr + 1;
}

}  // namespace cldnn

#endif  // GPU_DEBUG_CONFIG
