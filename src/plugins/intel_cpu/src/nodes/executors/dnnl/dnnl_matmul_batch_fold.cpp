// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/executors/dnnl/dnnl_matmul_batch_fold.hpp"

#include <algorithm>
#include <common/memory_desc.hpp>
#include <cstddef>
#include <cstdint>
#include <oneapi/dnnl/dnnl.hpp>
#include <optional>
#include <vector>

namespace ov::intel_cpu {

namespace {

using dnnl::memory;

// Which inputs carry a batch dimension: both with the same size, only src (the weights broadcast) or only the
// weights (src broadcasts).
enum class BatchClass : std::uint8_t { Both, SrcOnly, WeiOnly };

struct BatchGroup {
    BatchClass cls;
    std::vector<size_t> axes;  // batch axes of the group, in order, size-1 axes excluded
};

bool isPlainStrided(const memory::desc& md) {
    if (md.get_format_kind() != memory::format_kind::blocked || md.get_inner_nblks() != 0) {
        return false;
    }
    const auto dims = md.get_dims();
    return std::all_of(dims.begin(), dims.end(), [](const memory::dim dim) {
        return dim > 0;
    });
}

// The axes of a group, then `inner` if given, can be addressed as one dimension: each axis steps over exactly the
// next one. Size-1 axes do not take part in addressing.
bool isContiguousRun(const memory::dims& dims,
                     const memory::dims& strides,
                     const std::vector<size_t>& axes,
                     const std::optional<size_t> inner = std::nullopt) {
    std::vector<size_t> run;
    for (const auto axis : axes) {
        if (dims[axis] != 1) {
            run.push_back(axis);
        }
    }
    if (inner) {
        run.push_back(*inner);
    }
    for (size_t i = 0; i + 1 < run.size(); ++i) {
        if (strides[run[i]] != dims[run[i + 1]] * strides[run[i + 1]]) {
            return false;
        }
    }
    return true;
}

memory::dim product(const memory::dims& dims, const std::vector<size_t>& axes) {
    memory::dim result = 1;
    for (const auto axis : axes) {
        result *= dims[axis];
    }
    return result;
}

// Stride of a merged batch dimension: the stride of its innermost axis that is not 1. Returns 0 when the tensor
// broadcasts over the whole group (the caller then uses the size of one folded matrix).
memory::dim mergedStride(const memory::dims& dims, const memory::dims& strides, const std::vector<size_t>& axes) {
    for (auto it = axes.rbegin(); it != axes.rend(); ++it) {
        if (dims[*it] != 1) {
            return strides[*it];
        }
    }
    return 0;
}

}  // namespace

std::optional<MatMulBatchFold> foldMatMulBatchDims(const memory::desc& src,
                                                   const memory::desc& wei,
                                                   const memory::desc& dst,
                                                   const bool transposeA) {
    const auto rank = static_cast<size_t>(src.get_ndims());
    if (rank < 3 || static_cast<size_t>(wei.get_ndims()) != rank || static_cast<size_t>(dst.get_ndims()) != rank) {
        return std::nullopt;
    }
    if (!isPlainStrided(src) || !isPlainStrided(wei) || !isPlainStrided(dst)) {
        return std::nullopt;
    }

    const auto srcDims = src.get_dims();
    const auto weiDims = wei.get_dims();
    const auto dstDims = dst.get_dims();
    const auto srcStrides = src.get_strides();
    const auto weiStrides = wei.get_strides();
    const auto dstStrides = dst.get_strides();

    // Classify the batch axes and group consecutive axes of the same class.
    std::vector<BatchGroup> groups;
    for (size_t axis = 0; axis + 2 < rank; ++axis) {
        const auto s = srcDims[axis];
        const auto w = weiDims[axis];
        BatchClass cls = BatchClass::Both;
        if (s == 1 && w == 1) {
            if (dstDims[axis] != 1) {
                return std::nullopt;
            }
            continue;
        }
        if (s == w) {
            cls = BatchClass::Both;
        } else if (w == 1) {
            cls = BatchClass::SrcOnly;
        } else if (s == 1) {
            cls = BatchClass::WeiOnly;
        } else {
            return std::nullopt;
        }
        if (dstDims[axis] != std::max(s, w)) {
            return std::nullopt;
        }
        if (groups.empty() || groups.back().cls != cls) {
            groups.push_back({cls, {}});
        }
        groups.back().axes.push_back(axis);
    }

    // Nothing to do when oneDNN can take the problem as is: at most 4 dimensions and every batch axis of one class.
    if (rank <= 4 && groups.size() <= 1) {
        return std::nullopt;
    }

    // Fold trailing src-only axes into M. src is [..., M, K], so they must step over M without a gap (and over
    // nothing else); same for dst [..., M, N]. A transposed src is [..., K, M], so its M is not the outer dimension.
    // When the axes cannot fold into M but form the whole batch, they merge into one batch axis that the weights
    // broadcast over, which oneDNN takes.
    std::vector<size_t> foldIntoM;
    if (!groups.empty() && groups.back().cls == BatchClass::SrcOnly) {
        const auto& axes = groups.back().axes;
        const auto mAxis = rank - 2;
        if (!transposeA && isContiguousRun(srcDims, srcStrides, axes, mAxis) &&
            isContiguousRun(dstDims, dstStrides, axes, mAxis)) {
            foldIntoM = axes;
            groups.pop_back();
        }
    }

    // What remains must merge into a single batch axis: one group, as consecutive groups differ in class.
    if (groups.size() > 1) {
        return std::nullopt;
    }
    const auto batchAxes = groups.empty() ? std::vector<size_t>{} : groups.front().axes;
    if (!isContiguousRun(srcDims, srcStrides, batchAxes) || !isContiguousRun(weiDims, weiStrides, batchAxes) ||
        !isContiguousRun(dstDims, dstStrides, batchAxes)) {
        return std::nullopt;
    }

    const auto foldedM = product(srcDims, foldIntoM);
    auto makeDesc =
        [&](const memory::desc& md, const memory::dims& dims, const memory::dims& strides, const bool foldsIntoM) {
            const memory::dims newDims{product(dims, batchAxes),
                                       dims[rank - 2] * (foldsIntoM ? foldedM : 1),
                                       dims[rank - 1]};
            auto batchStride = mergedStride(dims, strides, batchAxes);
            if (batchStride == 0) {
                batchStride = newDims[1] * strides[rank - 2];
            }
            const memory::dims newStrides{batchStride, strides[rank - 2], strides[rank - 1]};
            memory::desc folded(newDims, md.get_data_type(), newStrides);
            // A view into a larger buffer keeps its offset.
            folded.get()->offset0 = md.get()->offset0;
            return folded;
        };

    return MatMulBatchFold{makeDesc(src, srcDims, srcStrides, true),
                           makeDesc(wei, weiDims, weiStrides, false),
                           makeDesc(dst, dstDims, dstStrides, true)};
}

}  // namespace ov::intel_cpu
