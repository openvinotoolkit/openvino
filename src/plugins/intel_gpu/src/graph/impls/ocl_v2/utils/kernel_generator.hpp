// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>
#include <string_view>

#include "common_utils/jitter.hpp"
#include "common_utils/kernel_generator_base.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"

namespace cldnn {
struct program_node;
}  // namespace cldnn

namespace ov::intel_gpu::ocl {

// Checks for ImplementationManager::validate_impl() of implementations whose kernels use sub-group built-ins.
//
// supports_sub_groups(): the device can run sub-group built-ins at all (cldnn::device_info::supports_sub_groups()).
// Every such implementation checks it, so that devices without sub-groups (NVIDIA) never select one.
//
// supports_sub_group_size(): in addition, the device can run a kernel compiled with a required sub-group size of
// sub_group_size. Implementations whose kernels hardcode that size check it. Those that choose the size from the
// architecture or the data type pick one the device supports, so the first check is enough for them.
bool supports_sub_groups(const cldnn::program_node& node);
bool supports_sub_group_size(const cldnn::device_info& info, size_t sub_group_size);
bool supports_sub_group_size(const cldnn::program_node& node, size_t sub_group_size);

class KernelGenerator : public KernelGeneratorBase {
public:
    // kernel name is the id used to find kernel in database while suffix is an optional identifier of specific stage
    // for multi-stage implementations which makes kernel names more clear in any kind of profiles
    explicit KernelGenerator(std::string_view name, std::string_view suffix = "") : m_kernel_name(name), m_stage_suffix(suffix) {}

    // Code generator is not supposed to be copied/moved as it's mainly used once to produce KernelData
    // or to query DispatchDataFunc during importing compiled blob. After that generators can be removed
    KernelGenerator(const KernelGenerator&) = delete;
    KernelGenerator(KernelGenerator&&) = delete;
    KernelGenerator& operator=(const KernelGenerator&) = delete;
    KernelGenerator& operator=(KernelGenerator&&) = delete;
    ~KernelGenerator() override = default;

    [[nodiscard]] KernelData get_kernel_data(const RuntimeParams& params) const override;

protected:
    // Defines mapping between kernel argument and primitive_inst's memory buffers
    // Count of elements in the vector must match count of kernel arguments
    [[nodiscard]] virtual Arguments get_arguments_desc(const RuntimeParams& params) const;

    // Extra jit constants that are added to kernel template to specialize it for the particular use case
    [[nodiscard]] virtual JitConstants get_jit_constants(const RuntimeParams& params) const;

    // Returns actual name of the kernel which is inserted instead of KERNEL(some_name) in oclc code
    [[nodiscard]] virtual std::string get_entry_point(const RuntimeParams& params) const;

    // Returns build options that are passed to OCL compiler
    [[nodiscard]] virtual std::string get_build_options(const RuntimeParams& params) const;

    [[nodiscard]] JitConstants make_base_jit_constants(const RuntimeParams& params) const;
    [[nodiscard]] static JitConstants make_tensors_jit_constants(const RuntimeParams& params);
    [[nodiscard]] static std::string build_code(std::string_view template_name, const JitConstants& jit_constants, const std::string& entry_point);
    static void add_fused_ops_arguments(Arguments& args, const RuntimeParams& params);

    [[nodiscard]] const std::string& get_kernel_name() const {
        return m_kernel_name;
    }

private:
    std::string m_kernel_name;
    std::string m_stage_suffix;
};

}  // namespace ov::intel_gpu::ocl
