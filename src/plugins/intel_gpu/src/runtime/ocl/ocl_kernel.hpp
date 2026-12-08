// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "ocl_common.hpp"
#include "ocl_memory.hpp"
#include "intel_gpu/runtime/kernel_args.hpp"
#include "intel_gpu/runtime/kernel.hpp"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace cldnn {
namespace ocl {

class ocl_kernel : public kernel {
public:
    struct BoundArg {
        enum class Kind : uint8_t { NONE = 0, USM_PTR = 1, SCALAR = 2, LOCAL_SIZE = 3 };
        Kind kind = Kind::NONE;
        uint8_t size = 0;
        uint32_t alloc_id = 0;
        uint64_t bits = 0;
    };

private:
    ocl_kernel_type _compiled_kernel;
    std::string _kernel_id;
    std::shared_ptr<std::vector<BoundArg>> _bound_args;

public:
    ocl_kernel(ocl_kernel_type compiled_kernel,
               const std::string& kernel_id,
               std::shared_ptr<std::vector<BoundArg>> bound_args = nullptr)
        : _compiled_kernel(compiled_kernel)
        , _kernel_id(kernel_id)
        , _bound_args(bound_args ? std::move(bound_args) : std::make_shared<std::vector<BoundArg>>()) {}

    std::string get_id() const override { return _kernel_id; }
    const ocl_kernel_type& get_handle() const { return _compiled_kernel; }
    ocl_kernel_type& get_handle() { return _compiled_kernel; }
    std::vector<BoundArg>& get_bound_args() { return *_bound_args; }
    void invalidate_bound_args() { _bound_args->clear(); }
    std::shared_ptr<kernel> clone(bool reuse_kernel_handle = false) const override {
        if (reuse_kernel_handle) {
            return std::make_shared<ocl_kernel>(get_handle(), _kernel_id, _bound_args);
        }

        return std::make_shared<ocl_kernel>(get_handle().clone(), _kernel_id, std::make_shared<std::vector<BoundArg>>());
    }
    bool is_same(const kernel &other) const override {
        const auto* other_ptr = dynamic_cast<const ocl_kernel*>(&other);
        if (other_ptr == nullptr) {
            return false;
        }
        return get_handle().get() == other_ptr->get_handle().get();
    }

    std::vector<uint8_t> get_binary() const override;
    std::string get_build_log() const override;
};

}  // namespace ocl
}  // namespace cldnn
