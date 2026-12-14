// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "kernel.hpp"

#include <memory>
#include <string>
#include <vector>

namespace cldnn {

/// @brief Defines possible kernel formats
enum class KernelFormat {
    SOURCE,     ///< source code format
    NATIVE_BIN, ///< device native binary format
};

/// @brief Interface for building the GPU kernels. Implementations must be thread-safe to support case where multiple threads use single builder.
class kernel_builder {
public:
    virtual ~kernel_builder() = default;
    virtual void build_kernels(const void *src, size_t src_bytes, KernelFormat src_format, const std::string &options, std::vector<kernel::ptr> &out) const = 0;

    /// @brief The revision of the changes the builder makes to the compiler's binary before returning it, which is the
    /// binary kernels_cache stores. A builder that changes them changes the revision, so that the cache does not reuse
    /// binaries built the old way. Empty for a builder that returns the compiler's binary as it is.
    virtual std::string get_cache_revision() const { return {}; }
};

}  // namespace cldnn
