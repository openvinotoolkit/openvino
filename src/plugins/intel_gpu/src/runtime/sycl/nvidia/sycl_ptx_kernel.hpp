// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#pragma once

#include "../sycl_base_kernel.hpp"
#include "intel_gpu/runtime/kernel_args.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

// The CUDA driver handles are pointers to these structs (CUcontext, CUmodule, CUfunction); declaring them keeps
// cuda.h out of this header.
struct CUctx_st;
struct CUmod_st;
struct CUfunc_st;

namespace cldnn {
namespace sycl {

// A CUmodule loaded from PTX. It is unloaded when the last reference goes, which can be on any thread, so it
// remembers the context it was loaded into and unloads from that. A primary context is retained so that it outlives
// the module.
struct cuda_module {
    CUmod_st* cu_module{nullptr};
    CUctx_st* cu_context{nullptr};  // the context the module was loaded into
    int primary_ctx_device{-1};     // CUdevice whose primary context the module retains, or -1

    ~cuda_module();
};

// A kernel function looked up in a module. It holds the module, so the module stays loaded for as long as a pending
// launch holds the function.
struct cuda_function {
    std::shared_ptr<cuda_module> module;
    CUfunc_st* cu_function{nullptr};
    int max_threads_per_block{0};  // CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
    // CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: the static .shared variables, which count against the same limit as the
    // dynamic shared memory the __local arguments are placed in.
    int static_shared_bytes{0};
    // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, raised to what the device allows next to the static variables:
    // the most dynamic shared memory a launch can request.
    int max_dynamic_shared_bytes{0};
};

// The PTX of one compiled batch and the CUDA modules loaded from it, shared by every entry point of the batch and by
// their clones. Loading a module JIT-compiles the whole PTX, so it is done once per batch, not once per kernel.
class ptx_program {
public:
    // One module per grid layout (see sycl_ptx_kernel.cpp): the layout is baked into the PTX special registers, so
    // each layout a kernel is launched through needs its own rewritten module.
    static constexpr size_t layout_count = 3;

    // `ptx` is loaded for the CUDA device `cu_device` (a CUdevice, the native handle of the SYCL device), into its
    // primary context, which this object retains.
    ptx_program(std::string ptx, int cu_device);
    ~ptx_program();
    ptx_program(const ptx_program&) = delete;
    ptx_program& operator=(const ptx_program&) = delete;

    // The PTX as clBuildProgram produced it, which is what the kernel cache stores.
    const std::string& source() const { return _ptx; }

    // The context the modules are loaded into: the device's primary context, which the SYCL CUDA backend runs the
    // device's queues in. The caller of module() and capped_module() makes it current.
    CUctx_st* context() const { return _cu_context; }

    // The entry points of the PTX, in the order they appear: every kernel of the program.
    const std::vector<std::string>& entry_points() const { return _entry_points; }

    // Alignment, by parameter index, that each __local pointer parameter of entry point `kernel_name` needs: the
    // N of the '.align N' NVVM declares, which the PTX the kernel cache stores keeps. The vector has one entry per
    // parameter the entry point declares (none for an empty parameter list), 0 for the parameters that are not
    // __local pointers, and is empty for an entry point the PTX does not have. A __local argument is passed as its
    // offset into the dynamic shared memory, to which the entry point adds the start of that memory (see
    // add_dynamic_shared_base in sycl_ptx_kernel.cpp), so the offset only has to be a multiple of this alignment.
    const std::vector<uint32_t>& local_param_alignments(const std::string& kernel_name) const;

    // Size in bytes, by parameter index, of each parameter entry point `kernel_name` declares: what cuLaunchKernel
    // copies for it. 0 for a declaration whose size cannot be read from the PTX. Like local_param_alignments, it has
    // one entry per parameter and is empty for an entry point the PTX does not have.
    const std::vector<uint32_t>& param_sizes(const std::string& kernel_name) const;

    // Whether entry point `kernel_name` calls get_work_dim(), which reports 3 (see sycl_ptx_kernel.cpp).
    bool reads_work_dim(const std::string& kernel_name) const;

    // The work-group size entry point `kernel_name` requires with reqd_work_group_size, which NVVM writes as a .reqntid
    // directive and CUDA enforces on the block, in OpenCL dimension order; all 0 when it requires none.
    std::array<size_t, 3> required_local_size(const std::string& kernel_name) const;

    // Module for the given grid layout, loaded on first use (with context() current): for the plain layout when the
    // batch is built (sycl_ptx_kernel::prepare()), for the others by the launch that first needs it. requested_by
    // names the kernel that asked for it in error messages.
    std::shared_ptr<cuda_module> module(size_t layout_idx, const std::string& requested_by);

    // The same module compiled with CU_JIT_THREADS_PER_BLOCK = block_threads (with context() current). The caller
    // rounds block_threads up to a power of two, which bounds how many of these a program loads.
    std::shared_ptr<cuda_module> capped_module(size_t layout_idx,
                                               unsigned int block_threads,
                                               const std::string& requested_by);

private:
    // The text to load a module of the given grid layout from: _ptx with the start of the dynamic shared memory added
    // to every __local parameter (add_dynamic_shared_base) and its special registers rewritten for a CUDA launch with
    // that layout (rewrite_special_registers), both in sycl_ptx_kernel.cpp. Built at each load rather than kept, so
    // that the program holds one copy of the PTX.
    std::string load_text(size_t layout_idx) const;

    // What source() returns. Set once, by the constructor.
    std::string _ptx;
    const int _cu_device;
    CUctx_st* _cu_context{nullptr};
    // Whether any entry point has a __local parameter, which add_dynamic_shared_base has to relocate. Usually none
    // has, and load_text() then neither parses the entry points again nor relocates anything.
    bool _has_local_params{false};
    // The entry points, the local_param_alignments and param_sizes of each, those that call get_work_dim() and the
    // work-group size each requires, if any, read from the PTX once.
    std::vector<std::string> _entry_points;
    std::map<std::string, std::vector<uint32_t>> _local_alignments;
    std::map<std::string, std::vector<uint32_t>> _param_sizes;
    std::set<std::string> _work_dim_entry_points;
    std::map<std::string, std::array<size_t, 3>> _required_local_sizes;

    std::array<std::once_flag, layout_count> _module_once;
    std::array<std::shared_ptr<cuda_module>, layout_count> _modules;

    // Register-capped modules, keyed by grid layout and block size.
    std::mutex _capped_mutex;
    std::map<std::pair<size_t, unsigned int>, std::shared_ptr<cuda_module>> _capped_modules;
};

// One entry point of a ptx_program and the functions looked up for it. The native command of a launch can run after
// the caller has released the kernel, so the command holds this state rather than the kernel.
struct ptx_kernel_state {
    ptx_kernel_state(std::shared_ptr<ptx_program> program, std::string kernel_name);

    // Function to launch a block of `block_threads` work-items through the given grid layout, looked up (and its
    // module loaded) on first use, on the calling thread, so that a failure reaches the caller: by
    // sycl_ptx_kernel::prepare() for the plain layout when the kernel is built, and by launch() for the others.
    // The JIT sizes registers without knowing the block size, so a register-heavy kernel may not launch with a large
    // block; such a block gets the function from a module compiled with CU_JIT_THREADS_PER_BLOCK set to the block size
    // rounded up to a power of two.
    std::shared_ptr<cuda_function> function_for_launch(size_t layout_idx, unsigned int block_threads);

    const std::shared_ptr<ptx_program> program;
    const std::string kernel_name;
    // ptx_program::local_param_alignments, ptx_program::param_sizes and ptx_program::reads_work_dim for this entry
    // point, looked up once rather than at every launch.
    const std::vector<uint32_t> local_alignments;
    // cuLaunchKernel copies this many bytes for each argument, so launch() refuses an argument of any other size.
    const std::vector<uint32_t> param_sizes;
    // The number of parameters the entry point declares (local_alignments has one entry per parameter): cuLaunchKernel
    // reads that many argument pointers, so launch() refuses a different number of arguments.
    const size_t param_count;
    const bool reads_work_dim;
    // ptx_program::required_local_size for this entry point: the block a launch without a local size runs with, and
    // the only local size launch() accepts. All 0 when the kernel requires none.
    const std::array<size_t, 3> required_local_size;

private:
    std::array<std::once_flag, ptx_program::layout_count> _function_once;
    std::array<std::shared_ptr<cuda_function>, ptx_program::layout_count> _functions;

    // Functions from register-capped modules, keyed by grid layout and block size.
    std::mutex _capped_mutex;
    std::map<std::pair<size_t, unsigned int>, std::shared_ptr<cuda_function>> _capped_functions;
};

// A compiled PTX kernel with stored argument state.
// The CUmodule of the plain grid layout and the CUfunction in it are loaded by prepare() when the kernel is built; the
// other grid layouts and the register-capped modules are loaded by the first launch that needs them.
class sycl_ptx_kernel : public sycl_base_kernel {
public:
    // A kernel for the entry point `kernel_name` of `program`.
    sycl_ptx_kernel(std::shared_ptr<ptx_program> program, const std::string& kernel_name, const std::string& kernel_id)
        : _state(std::make_shared<ptx_kernel_state>(std::move(program), kernel_name))
        , _kernel_id(kernel_id) {}

    // A kernel sharing an existing entry point and its looked-up functions (a clone that reuses the handle).
    sycl_ptx_kernel(std::shared_ptr<ptx_kernel_state> state, const std::string& kernel_id)
        : _state(std::move(state))
        , _kernel_id(kernel_id) {}

    // --- kernel interface ---
    std::shared_ptr<kernel> clone(bool reuse_kernel_handle = false) const override;
    bool is_same(const kernel& other) const override;
    std::string get_id() const override { return _kernel_id; }
    std::vector<uint8_t> get_binary() const override;
    std::string get_build_log() const override { return {}; }

    // Loads the module of the plain grid layout (which JIT-compiles the batch's PTX, once per ptx_program) and looks up
    // this entry point in it. sycl_kernel_builder calls it when the batch is built, so that a PTX the JIT rejects
    // fails the build with the JIT's error log, as a failed clBuildProgram does, and the first launch does not pay for
    // the JIT. Calling it again does nothing.
    void prepare();

    // --- sycl_base_kernel interface ---
    void launch(::sycl::handler& cgh,
                const kernel_arguments_desc& args_desc) override;

private:
    std::shared_ptr<ptx_kernel_state> _state;
    std::string _kernel_id;
};

}  // namespace sycl
}  // namespace cldnn
