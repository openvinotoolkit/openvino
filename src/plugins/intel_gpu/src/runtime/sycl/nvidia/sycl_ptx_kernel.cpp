// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#include "sycl_ptx_kernel.hpp"
#include "../sycl_common.hpp"
#include "../sycl_memory.hpp"
#include "openvino/core/except.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"

#include <cuda.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <regex>
#include <string>
#include <utility>
#include <vector>

namespace cldnn {
namespace sycl {

namespace {

// CUDA launch limits. They are the same for every compute capability (CUDA Programming Guide, "Technical
// Specifications per Compute Capability"), so they are not queried from the device.
constexpr unsigned int CUDA_MAX_BLOCK_Z = 64;
constexpr unsigned int CUDA_MAX_BLOCK_THREADS = 1024;
constexpr unsigned int CUDA_MAX_GRID_X = 2147483647U;
constexpr unsigned int CUDA_MAX_GRID_YZ = 65535;

// How a launch places the work-groups on the CUDA grid axes, which cap y and z at 65535. OpenCL has no query for the
// number of work-groups, so kernel selection cannot avoid such counts, and the launch moves them to x by renaming the
// special registers in the PTX (see apply_grid_layout). The block is not remapped: dimension d of a work-group always
// runs on block axis d, and a local size beyond the CUDA block limits, which the device reports through
// CL_DEVICE_MAX_WORK_ITEM_SIZES, is refused (see choose_cuda_dispatch).
enum class grid_layout : uint8_t {
    plain,     // work-group dimension d on axis d
    swap_x_y,  // work-group dimensions 0 and 1 exchanged
    swap_x_z,  // work-group dimensions 0 and 2 exchanged
};
constexpr size_t grid_layout_count = 3;
static_assert(grid_layout_count == ptx_program::layout_count,
              "ptx_program::layout_count has to cover every grid layout");

const char* layout_name(grid_layout layout) {
    switch (layout) {
    case grid_layout::plain:
        return "plain";
    case grid_layout::swap_x_y:
        return "swap_x_y";
    case grid_layout::swap_x_z:
        return "swap_x_z";
    }
    return "unknown";
}

// %envreg9, which NVVM reads for get_work_dim() and patch_ptx_envreg leaves in place, becomes 3, the rank
// kernel_selector dispatches with (sycl_ptx_kernel::launch refuses the kernels that read it with any other rank).
constexpr char work_dim_register[] = "%envreg9";
constexpr char work_dim_value[] = "3";

// The PTX to load for a grid layout: %envreg9 replaced with the work dimension, and %ctaid/%nctaid renamed to the axes
// the layout puts the work-group dimensions on. NVVM expands every work-group built-in into reads of these registers at
// the call site, so the renaming reaches all of them.
std::string apply_grid_layout(const std::string& ptx, grid_layout layout) {
    static constexpr char axis_suffix[3] = {'x', 'y', 'z'};
    // grid_axis[d] is the CUDA grid axis that carries work-group dimension d.
    size_t grid_axis[3] = {0, 1, 2};
    if (layout == grid_layout::swap_x_y) {
        std::swap(grid_axis[0], grid_axis[1]);
    } else if (layout == grid_layout::swap_x_z) {
        std::swap(grid_axis[0], grid_axis[2]);
    }
    const size_t work_dim_len = std::strlen(work_dim_register);

    std::string out;
    out.reserve(ptx.size());
    for (size_t i = 0; i < ptx.size();) {
        if (ptx[i] != '%') {
            out += ptx[i++];
            continue;
        }
        bool replaced = false;
        // A whole register name: %envreg9 is not the start of %envreg90.
        if (ptx.compare(i, work_dim_len, work_dim_register) == 0 &&
            (i + work_dim_len == ptx.size() || !std::isdigit(static_cast<unsigned char>(ptx[i + work_dim_len])))) {
            out += work_dim_value;
            i += work_dim_len;
            replaced = true;
        }
        // The leading '%' keeps the prefixes apart: '%ctaid.' never matches inside '%nctaid.'.
        for (const char* prefix : {"%ctaid.", "%nctaid."}) {
            if (replaced) {
                break;
            }
            const size_t len = std::strlen(prefix);
            if (i + len >= ptx.size() || ptx.compare(i, len, prefix) != 0) {
                continue;
            }
            const char* suffix = std::find(std::begin(axis_suffix), std::end(axis_suffix), ptx[i + len]);
            if (suffix == std::end(axis_suffix)) {
                continue;
            }
            out += prefix;
            out += axis_suffix[grid_axis[static_cast<size_t>(suffix - std::begin(axis_suffix))]];
            i += len + 1;
            replaced = true;
        }
        if (!replaced) {
            out += ptx[i++];
        }
    }
    return out;
}

// The text CUDA gives for an error code.
const char* cuda_error_string(CUresult result) {
    const char* text = nullptr;
    cuGetErrorString(result, &text);
    return text != nullptr ? text : "unknown error";
}

// Throws for a CUDA call that failed; `what` names the call and what it was for.
[[noreturn]] void throw_cuda_error(CUresult result, const std::string& what) {
    OPENVINO_THROW("[GPU] ", what, " failed with CUDA error ", static_cast<int>(result), ": ",
                   cuda_error_string(result));
}

// Makes `ctx` current on this thread for its lifetime and restores the thread's previous context afterwards.
// Nothing is pushed when `ctx` is null or already current.
class scoped_cuda_context {
public:
    explicit scoped_cuda_context(CUcontext ctx) {
        CUcontext current = nullptr;
        (void)cuCtxGetCurrent(&current);
        _pushed = ctx != nullptr && ctx != current && cuCtxPushCurrent(ctx) == CUDA_SUCCESS;
    }
    ~scoped_cuda_context() {
        if (_pushed) {
            CUcontext popped = nullptr;
            (void)cuCtxPopCurrent(&popped);
        }
    }
    scoped_cuda_context(const scoped_cuda_context&) = delete;
    scoped_cuda_context& operator=(const scoped_cuda_context&) = delete;

private:
    bool _pushed = false;
};

}  // anonymous namespace

cuda_module::~cuda_module() {
    if (cu_module) {
        CUresult r;
        {
            scoped_cuda_context guard(cu_context);
            r = cuModuleUnload(cu_module);
        }
        if (r != CUDA_SUCCESS) {
            GPU_DEBUG_LOG << "[GPU] cuModuleUnload failed: " << cuda_error_string(r) << std::endl;
        }
        cu_module = nullptr;
    }
    if (primary_ctx_device >= 0) {
        (void)cuDevicePrimaryCtxRelease(static_cast<CUdevice>(primary_ctx_device));
        primary_ctx_device = -1;
    }
}

std::shared_ptr<kernel> sycl_ptx_kernel::clone(bool reuse_kernel_handle) const {
    // The PTX and the modules loaded from it are shared either way. Reusing the handle shares the looked-up
    // functions as well; otherwise the clone looks them up again, which is cheap. Arguments stay per kernel.
    if (reuse_kernel_handle) {
        return std::make_shared<sycl_ptx_kernel>(_state, _kernel_id);
    }
    return std::make_shared<sycl_ptx_kernel>(_state->program, _state->kernel_name, _kernel_id);
}

bool sycl_ptx_kernel::is_same(const kernel& other) const {
    // Like the OpenCL kernel handle this compares, the entry point state is shared only by kernels that reuse a
    // handle (clone(true)); kernels built or cloned separately load their own functions even from equal PTX.
    const auto* o = dynamic_cast<const sycl_ptx_kernel*>(&other);
    return o != nullptr && _state == o->_state;
}

std::vector<uint8_t> sycl_ptx_kernel::get_binary() const {
    const auto& ptx = _state->program->source();
    return std::vector<uint8_t>(ptx.begin(), ptx.end());
}

namespace {

// Loads `ptx` as a module. A non-zero `min_threads` tells the JIT the block size the kernels launch with
// (CU_JIT_THREADS_PER_BLOCK), so that ptxas keeps their registers within what that many work-items can share.
// `requested_by` names the kernel that asked for the module in error messages.
std::shared_ptr<cuda_module> load_cuda_module(const std::string& ptx,
                                              unsigned int min_threads,
                                              const std::string& requested_by) {
    CUmodule mod = nullptr;
    CUresult load_res;
    if (min_threads == 0) {
        load_res = cuModuleLoadData(&mod, ptx.c_str());
    } else {
        CUjit_option option = CU_JIT_THREADS_PER_BLOCK;
        void* value = reinterpret_cast<void*>(static_cast<uintptr_t>(min_threads));
        load_res = cuModuleLoadDataEx(&mod, ptx.c_str(), 1, &option, &value);
    }
    if (load_res != CUDA_SUCCESS) {
        throw_cuda_error(load_res,
                         std::string(min_threads == 0 ? "cuModuleLoadData" : "cuModuleLoadDataEx") + " for kernel '" +
                             requested_by + "'");
    }
    auto module = std::make_shared<cuda_module>();
    module->cu_module = mod;

    // The module is unloaded from the context current here (the SYCL device's, inside a host_task). A primary
    // context is retained so that it outlives the module even if the SYCL runtime releases it first; unloading from
    // a released primary context fails with CUDA_ERROR_CONTEXT_IS_DESTROYED. Other contexts cannot be retained.
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) == CUDA_SUCCESS && ctx != nullptr) {
        module->cu_context = ctx;
        CUdevice dev = 0;
        CUcontext primary = nullptr;
        if (cuCtxGetDevice(&dev) == CUDA_SUCCESS && cuDevicePrimaryCtxRetain(&primary, dev) == CUDA_SUCCESS) {
            if (primary == ctx) {
                module->primary_ctx_device = static_cast<int>(dev);
            } else {
                (void)cuDevicePrimaryCtxRelease(dev);
            }
        }
    }
    return module;
}

// Looks up `kernel_name` in `module`.
std::shared_ptr<cuda_function> get_cuda_function(const std::shared_ptr<cuda_module>& module,
                                                 const std::string& kernel_name) {
    CUfunction func = nullptr;
    CUresult r = cuModuleGetFunction(&func, module->cu_module, kernel_name.c_str());
    if (r != CUDA_SUCCESS) {
        throw_cuda_error(r, "cuModuleGetFunction for '" + kernel_name + "'");
    }

    int max_threads = 0;
    r = cuFuncGetAttribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, func);
    if (r != CUDA_SUCCESS) {
        throw_cuda_error(r, "cuFuncGetAttribute(MAX_THREADS_PER_BLOCK) for '" + kernel_name + "'");
    }

    int static_shared_bytes = 0;
    r = cuFuncGetAttribute(&static_shared_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, func);
    if (r != CUDA_SUCCESS) {
        throw_cuda_error(r, "cuFuncGetAttribute(SHARED_SIZE_BYTES) for '" + kernel_name + "'");
    }

    auto function = std::make_shared<cuda_function>();
    function->module = module;
    function->cu_function = func;
    function->max_threads_per_block = max_threads;
    function->static_shared_bytes = static_shared_bytes;
    return function;
}

// Whether ptx[first, last) reads %envreg9, the register NVVM reads for get_work_dim(), as a whole register name.
bool ptx_reads_work_dim(const std::string& ptx, size_t first, size_t last) {
    static constexpr char reg[] = "%envreg9";
    static constexpr size_t len = sizeof(reg) - 1;
    for (size_t pos = ptx.find(reg, first); pos != std::string::npos && pos + len <= last; pos = ptx.find(reg, pos + len)) {
        if (pos + len == ptx.size() || !std::isdigit(static_cast<unsigned char>(ptx[pos + len]))) {
            return true;
        }
    }
    return false;
}

}  // anonymous namespace

ptx_program::ptx_program(std::string ptx) : _ptx(std::move(ptx)) {
    // A parameter list holds no ')', so it ends at the first one after '.entry name('; parameters are separated by
    // ',', which neither a declaration nor the comment patch_ptx_local leaves contains.
    static const std::regex entry_re(R"(\.entry\s+([\w.$]+)\s*\(([^)]*)\))");
    static const std::regex local_align_re(R"(/\*\s*\.ptr\s+\.shared\s+\.align\s+(\d+)\s*\*/)");
    for (std::sregex_iterator it(_ptx.begin(), _ptx.end(), entry_re), end; it != end; ++it) {
        _entry_points.push_back((*it)[1].str());
        auto& alignments = _local_alignments[_entry_points.back()];
        const std::string params = (*it)[2].str();
        size_t start = 0;
        while (true) {
            const size_t comma = params.find(',', start);
            const std::string param = params.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
            std::smatch m;
            alignments.push_back(std::regex_search(param, m, local_align_re)
                                     ? static_cast<uint32_t>(std::stoul(m[1].str()))
                                     : 0U);
            if (comma == std::string::npos) {
                break;
            }
            start = comma + 1;
        }
    }

    // The entry points that read %envreg9 (get_work_dim(), see work_dim_register), which sycl_ptx_kernel::launch
    // runs with three-dimensional NDRanges only. The text from one .entry or .func to the next is one definition; a
    // .func that reads the register may be called from any entry point, so it counts against all of them.
    static const std::regex function_re(R"(\.(entry|func)\b)");
    static const std::regex entry_name_re(R"(\.entry\s+([\w.$]+))");
    std::vector<size_t> starts;
    for (std::sregex_iterator it(_ptx.begin(), _ptx.end(), function_re), end; it != end; ++it) {
        starts.push_back(static_cast<size_t>(it->position()));
    }
    bool func_reads_work_dim = false;
    for (size_t i = 0; i < starts.size(); ++i) {
        const size_t last = i + 1 < starts.size() ? starts[i + 1] : _ptx.size();
        if (!ptx_reads_work_dim(_ptx, starts[i], last)) {
            continue;
        }
        std::smatch m;
        if (std::regex_search(_ptx.cbegin() + starts[i], _ptx.cbegin() + last, m, entry_name_re,
                              std::regex_constants::match_continuous)) {
            _work_dim_entry_points.insert(m[1].str());
        } else {
            func_reads_work_dim = true;
        }
    }
    if (func_reads_work_dim) {
        _work_dim_entry_points.insert(_entry_points.begin(), _entry_points.end());
    }
}

const std::vector<uint32_t>& ptx_program::local_param_alignments(const std::string& kernel_name) const {
    static const std::vector<uint32_t> none;
    const auto it = _local_alignments.find(kernel_name);
    return it != _local_alignments.end() ? it->second : none;
}

bool ptx_program::reads_work_dim(const std::string& kernel_name) const {
    return _work_dim_entry_points.count(kernel_name) != 0;
}

std::shared_ptr<cuda_module> ptx_program::module(size_t layout_idx, const std::string& requested_by) {
    OPENVINO_ASSERT(layout_idx < layout_count,
                    "[GPU] Invalid work-group layout index ", layout_idx, " for kernel '", requested_by, "'");
    std::call_once(_module_once[layout_idx], [&]() {
        _modules[layout_idx] =
            load_cuda_module(apply_grid_layout(_ptx, static_cast<grid_layout>(layout_idx)), 0, requested_by);
    });
    return _modules[layout_idx];
}

std::shared_ptr<cuda_module> ptx_program::capped_module(size_t layout_idx,
                                                        unsigned int block_threads,
                                                        const std::string& requested_by) {
    std::lock_guard<std::mutex> lock(_capped_mutex);
    auto& capped = _capped_modules[{layout_idx, block_threads}];
    if (!capped) {
        capped = load_cuda_module(apply_grid_layout(_ptx, static_cast<grid_layout>(layout_idx)),
                                  block_threads,
                                  requested_by);
    }
    return capped;
}

ptx_kernel_state::ptx_kernel_state(std::shared_ptr<ptx_program> program, std::string kernel_name)
    : program(std::move(program))
    , kernel_name(std::move(kernel_name))
    , local_alignments(this->program->local_param_alignments(this->kernel_name))
    , reads_work_dim(this->program->reads_work_dim(this->kernel_name)) {}

std::shared_ptr<cuda_function> ptx_kernel_state::function_for_launch(size_t layout_idx, unsigned int block_threads) {
    OPENVINO_ASSERT(layout_idx < ptx_program::layout_count,
                    "[GPU] Invalid work-group layout index ", layout_idx, " for kernel '", kernel_name, "'");
    std::call_once(_function_once[layout_idx], [&]() {
        _functions[layout_idx] = get_cuda_function(program->module(layout_idx, kernel_name), kernel_name);
    });
    const auto& plain = _functions[layout_idx];
    if (block_threads <= static_cast<unsigned int>(plain->max_threads_per_block)) {
        return plain;
    }

    // Lock order is always this state, then the program: the program never calls back into a kernel's state.
    std::lock_guard<std::mutex> lock(_capped_mutex);
    auto& capped = _capped_functions[{layout_idx, block_threads}];
    if (!capped) {
        capped = get_cuda_function(program->capped_module(layout_idx, block_threads, kernel_name), kernel_name);
    }

    if (block_threads > static_cast<unsigned int>(capped->max_threads_per_block)) {
        OPENVINO_THROW("[GPU] Kernel '", kernel_name, "' cannot be launched with ", block_threads,
                       " work-items per work-group: the CUDA function allows at most ",
                       plain->max_threads_per_block, ", and ", capped->max_threads_per_block,
                       " when compiled for that block size");
    }
    return capped;
}

namespace {

// How a launch puts the NDRange on the CUDA axes: the grid layout and the block and grid extents it gives.
struct cuda_dispatch {
    grid_layout layout = grid_layout::plain;
    unsigned int block[3] = {1, 1, 1};
    unsigned int grid[3] = {1, 1, 1};

    unsigned int block_threads() const { return block[0] * block[1] * block[2]; }
    // An NDRange with a zero extent has no work-items. A block extent is never 0, so the grid tells.
    bool empty() const { return grid[0] == 0 || grid[1] == 0 || grid[2] == 0; }

    // For error messages: a kernel is launched with many shapes, and a failure is only reproducible with the one
    // that failed.
    std::string to_string() const {
        return "grid (" + std::to_string(grid[0]) + ", " + std::to_string(grid[1]) + ", " + std::to_string(grid[2]) +
               "), block (" + std::to_string(block[0]) + ", " + std::to_string(block[1]) + ", " +
               std::to_string(block[2]) + "), grid layout " + layout_name(layout);
    }
};

// Work-items per block an NDRange that states no local size gets: CUDA caps registers at 255 per work-item, so every
// kernel can run 256 work-items to a block on a 64K-register SM, and the capped-module fallback is never needed.
constexpr size_t default_block_threads = 256;

// The block for an NDRange that states no local size, standing in for the choice the OpenCL runtime makes for a NULL
// local_work_size. Each dimension, from 0 on, takes the largest size that divides its global size, within what is
// left of default_block_threads (and CUDA's 64 for dimension 2). It has to divide: the grid has no partial blocks, so
// any other size would run work-items past the global size, which the kernel cannot tell apart.
void default_local_size(const size_t global[3], size_t local[3]) {
    size_t budget = default_block_threads;
    for (size_t d = 0; d < 3; ++d) {
        const size_t cap = d == 2 ? std::min<size_t>(budget, CUDA_MAX_BLOCK_Z) : budget;
        local[d] = 1;
        for (size_t l = std::min(global[d], cap); l > 1; --l) {
            if (global[d] % l == 0) {
                local[d] = l;
                break;
            }
        }
        budget /= local[d];
    }
}

// Chooses how the NDRange of `gws` and `lws` runs on the CUDA axes. `kernel_name` names the kernel in errors.
cuda_dispatch choose_cuda_dispatch(const std::vector<size_t>& gws,
                                   const std::vector<size_t>& lws,
                                   const std::string& kernel_name) {
    // Work-group size and count per NDRange dimension, kept in size_t until they are checked against the CUDA limits
    // so that an extent of 2^32 + 1 cannot wrap to 1. Without a local size the block is chosen here, as the OpenCL
    // runtime would; a dimension the local size leaves out runs one work-item per block.
    size_t global_extent[3];
    size_t block_extent[3];
    size_t grid_extent[3];
    for (size_t d = 0; d < 3; ++d) {
        global_extent[d] = d < gws.size() ? gws[d] : 1;
        block_extent[d] = (d < lws.size() && lws[d] > 0) ? lws[d] : 1;
    }
    if (lws.empty()) {
        default_local_size(global_extent, block_extent);
    }
    // A grid has no partial blocks, so a local size that does not divide the global size would launch work-items past
    // it that the kernel cannot tell apart. OpenCL 2.0 allows such a last work-group to be smaller; that is not
    // implemented here, so the launch is refused instead.
    for (size_t d = 0; d < 3; ++d) {
        if (global_extent[d] % block_extent[d] != 0) {
            OPENVINO_THROW("[GPU] Kernel '", kernel_name, "' cannot be launched: its local size ", block_extent[d],
                           " does not divide its global size ", global_extent[d], " in dimension ", d,
                           ", and partial work-groups are not supported");
        }
        grid_extent[d] = global_extent[d] / block_extent[d];
    }

    // Dimension d of a work-group runs on block axis d, so the local size has to fit the CUDA block limits, which the
    // device reports through CL_DEVICE_MAX_WORK_ITEM_SIZES and CL_DEVICE_MAX_WORK_GROUP_SIZE: at most 1024 work-items,
    // and at most 64 along z. A local size beyond them is refused, as a local size that does not divide the global size
    // is; splitting a work-group across blocks would break barriers and __local sharing. The extents are checked one by
    // one first, so that the product cannot overflow.
    if (block_extent[0] > CUDA_MAX_BLOCK_THREADS || block_extent[1] > CUDA_MAX_BLOCK_THREADS ||
        block_extent[2] > CUDA_MAX_BLOCK_THREADS ||
        block_extent[0] * block_extent[1] * block_extent[2] > CUDA_MAX_BLOCK_THREADS) {
        OPENVINO_THROW("[GPU] Kernel '", kernel_name, "' cannot be launched: its work-group (",
                       block_extent[0], ", ", block_extent[1], ", ", block_extent[2], ") has more than ",
                       CUDA_MAX_BLOCK_THREADS, " work-items, the most a CUDA block can hold");
    }
    if (block_extent[2] > CUDA_MAX_BLOCK_Z) {
        OPENVINO_THROW("[GPU] Kernel '", kernel_name, "' cannot be launched: its work-group (", block_extent[0], ", ",
                       block_extent[1], ", ", block_extent[2], ") has more than ", CUDA_MAX_BLOCK_Z,
                       " work-items in dimension 2, the most a CUDA block holds along z");
    }

    // CUDA caps grid.y and grid.z at 65535, and OpenCL has no query for that limit. A work-group count above it along
    // dimension 1 or 2 is moved to x, and apply_grid_layout renames %ctaid/%nctaid to match. Work-groups are
    // independent, so their order does not matter and any exchange will do.
    cuda_dispatch dispatch;
    if (grid_extent[1] > CUDA_MAX_GRID_YZ) {
        dispatch.layout = grid_layout::swap_x_y;
    } else if (grid_extent[2] > CUDA_MAX_GRID_YZ) {
        dispatch.layout = grid_layout::swap_x_z;
    }

    size_t grid_axes[3] = {grid_extent[0], grid_extent[1], grid_extent[2]};
    if (dispatch.layout == grid_layout::swap_x_y) {
        std::swap(grid_axes[0], grid_axes[1]);
    } else if (dispatch.layout == grid_layout::swap_x_z) {
        std::swap(grid_axes[0], grid_axes[2]);
    }

    if (grid_axes[0] > CUDA_MAX_GRID_X || grid_axes[1] > CUDA_MAX_GRID_YZ || grid_axes[2] > CUDA_MAX_GRID_YZ) {
        OPENVINO_THROW("[GPU] Kernel '", kernel_name, "' cannot be launched: its work-group count (",
                       grid_extent[0], ", ", grid_extent[1], ", ", grid_extent[2], ") does not fit a CUDA grid, ",
                       "which takes more than ", CUDA_MAX_GRID_YZ, " work-groups along one dimension only, and at most ",
                       CUDA_MAX_GRID_X, " along that one");
    }

    // Every extent is within unsigned int here.
    for (size_t axis = 0; axis < 3; ++axis) {
        dispatch.block[axis] = static_cast<unsigned int>(block_extent[axis]);
        dispatch.grid[axis] = static_cast<unsigned int>(grid_axes[axis]);
    }
    return dispatch;
}

using rw_accessor = ::sycl::accessor<std::byte, 1, ::sycl::access::mode::read_write>;

// Where the device address of a buffer argument comes from. A gpu_buffer is reached through an accessor of the
// command group, whose address is only known inside the task; the address of a USM allocation is known when the
// launch is recorded.
struct buffer_arg {
    static constexpr size_t no_accessor = static_cast<size_t>(-1);

    size_t accessor = no_accessor;  // index of the gpu_buffer's accessor
    size_t byte_offset = 0;         // of the argument within the gpu_buffer
    CUdeviceptr usm_ptr = 0;        // address of a USM argument
};

// Size in bytes of a scalar argument.
size_t scalar_size(scalar_desc::Types type) {
    switch (type) {
    case scalar_desc::Types::UINT8:
    case scalar_desc::Types::INT8:
        return 1;
    case scalar_desc::Types::UINT16:
    case scalar_desc::Types::INT16:
        return 2;
    case scalar_desc::Types::UINT32:
    case scalar_desc::Types::INT32:
    case scalar_desc::Types::FLOAT32:
        return 4;
    case scalar_desc::Types::UINT64:
    case scalar_desc::Types::INT64:
    case scalar_desc::Types::FLOAT64:
        return 8;
    }
    OPENVINO_THROW("[GPU] Unknown scalar argument type ", static_cast<int>(type));
}

// The parameters of one cuLaunchKernel call: one pointer per kernel parameter, each to an 8-byte slot that holds its
// value (every OpenCL kernel argument value fits in one), and the dynamic shared memory the __local arguments take.
// The pointers point into `values`, so the struct is moved but never copied.
struct kernel_params {
    std::vector<uint64_t> values;
    std::vector<void*> pointers;
    unsigned int shared_mem_bytes = 0;

    kernel_params() = default;
    kernel_params(const kernel_params&) = delete;
    kernel_params& operator=(const kernel_params&) = delete;
    kernel_params(kernel_params&&) = default;
    kernel_params& operator=(kernel_params&&) = default;
};

// Builds the parameters of `function` for `args` (inside host_task, where the accessors' addresses are known).
kernel_params build_kernel_params(const std::vector<sycl_base_kernel::arg_t>& args,
                                  const std::vector<buffer_arg>& buffers,
                                  const std::vector<rw_accessor>& accessors,
                                  ::sycl::interop_handle& ih,
                                  const cuda_function& function,
                                  const std::vector<uint32_t>& local_alignments) {
    using kind_t = sycl_base_kernel::arg_t::kind_t;
    kernel_params params;
    params.values.assign(args.size(), 0);
    params.pointers.resize(args.size());

    // __local arguments are .shared addresses. The function's static .shared variables (its __local arrays, the
    // collectives' buffer of compat_wg.cl) take the start of the window, so the arguments follow them, each at the
    // alignment it needs.
    uint64_t smem_offset = static_cast<uint64_t>(function.static_shared_bytes);

    for (size_t i = 0; i < args.size(); ++i) {
        const auto& arg = args[i];
        void* slot = &params.values[i];
        params.pointers[i] = slot;
        switch (arg.kind) {
        case kind_t::BUFFER: {
            const auto& buffer = buffers[i];
            CUdeviceptr ptr = buffer.usm_ptr;
            if (buffer.accessor != buffer_arg::no_accessor) {
                const auto native = ih.get_native_mem<::sycl::backend::ext_oneapi_cuda>(accessors[buffer.accessor]);
                ptr = reinterpret_cast<CUdeviceptr>(native) + buffer.byte_offset;
            }
            std::memcpy(slot, &ptr, sizeof(ptr));
            break;
        }
        case kind_t::SCALAR:
            std::memcpy(slot, &arg.scalar.v, scalar_size(arg.scalar.t));
            break;
        case kind_t::LOCAL_MEM: {
            // The parameter value is the argument's address in the .shared window, rounded up to the alignment the
            // kernel was compiled to assume for it.
            const uint64_t align = (i < local_alignments.size() && local_alignments[i] > 0)
                                       ? local_alignments[i]
                                       : ptx_program::default_local_alignment;
            smem_offset = (smem_offset + align - 1) / align * align;
            std::memcpy(slot, &smem_offset, sizeof(smem_offset));
            smem_offset += static_cast<uint64_t>(arg.local_size);
            break;
        }
        }
    }

    // The dynamic shared memory to request: everything past the static variables up to the end of the last
    // __local argument, alignment padding included.
    params.shared_mem_bytes =
        static_cast<unsigned int>(smem_offset - static_cast<uint64_t>(function.static_shared_bytes));
    return params;
}

}  // anonymous namespace

void sycl_ptx_kernel::launch(::sycl::handler& cgh, const kernel_arguments_desc& args_desc) {
    // get_work_dim() reports 3 (see work_dim_register), so a kernel that calls it runs with three-dimensional NDRanges
    // only, rather than see a rank that is not its own.
    const size_t work_dim = args_desc.workGroups.global.size();
    if (_state->reads_work_dim && work_dim != 3) {
        OPENVINO_THROW("[GPU] Kernel '", _state->kernel_name, "' cannot be launched with a ", work_dim,
                       "-dimensional NDRange: it calls get_work_dim(), which reports 3 on NVIDIA");
    }
    auto args = stored_args();
    const cuda_dispatch dispatch =
        choose_cuda_dispatch(args_desc.workGroups.global, args_desc.workGroups.local, _state->kernel_name);

    // The owning stream has already wired the dependency events onto this command group (handler) and will submit it
    // and create the resulting event. Here the buffer arguments get their accessors and the dispatch is recorded.
    std::vector<rw_accessor> accessors;
    std::vector<buffer_arg> buffers(args.size());
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i].kind != arg_t::kind_t::BUFFER) {
            continue;
        }
        // As on the OpenCL backend, a memory argument the primitive does not provide is an error.
        OPENVINO_ASSERT(args[i].mem, "[GPU] Kernel '", _state->kernel_name, "' has no memory for argument ", i);
        if (const auto* buffer = dynamic_cast<const gpu_buffer*>(args[i].mem.get())) {
            buffers[i].accessor = accessors.size();
            buffers[i].byte_offset = buffer->get_byte_offset();
            accessors.push_back(buffer->create_rw_accessor(cgh));
        } else {
            buffers[i].usm_ptr = reinterpret_cast<CUdeviceptr>(args[i].mem->buffer_ptr());
        }
    }

    // The task can run after the caller has released this kernel, so it holds the entry point state, not the kernel.
    cldnn::sycl::host_task(cgh, [accessors = std::move(accessors),
                                 buffers = std::move(buffers),
                                 args = std::move(args),
                                 state = _state,
                                 dispatch](::sycl::interop_handle ih) {
        // As clEnqueueNDRangeKernel does since OpenCL 2.1, a command without work-items succeeds without launching
        // anything: cuLaunchKernel would reject the zero grid. The task still runs, so the ordering it was given holds.
        if (dispatch.empty()) {
            return;
        }
        const auto function =
            state->function_for_launch(static_cast<size_t>(dispatch.layout), dispatch.block_threads());
        kernel_params params = build_kernel_params(args, buffers, accessors, ih, *function, state->local_alignments);
        auto cu_stream = ih.get_native_queue<::sycl::backend::ext_oneapi_cuda>();
        const auto launch_shape = [&]() {
            return dispatch.to_string() + ", " + std::to_string(params.shared_mem_bytes) + " bytes of shared memory";
        };

        CUresult res = cuLaunchKernel(function->cu_function,
                                      dispatch.grid[0], dispatch.grid[1], dispatch.grid[2],
                                      dispatch.block[0], dispatch.block[1], dispatch.block[2],
                                      params.shared_mem_bytes,
                                      cu_stream,
                                      params.pointers.empty() ? nullptr : params.pointers.data(),
                                      nullptr);
        if (res != CUDA_SUCCESS) {
            throw_cuda_error(res, "cuLaunchKernel for '" + state->kernel_name + "' with " + launch_shape());
        }

#ifndef SYCL_EXT_ONEAPI_ENQUEUE_NATIVE_COMMAND
        // An ordinary host_task's event completes when this callback returns, so without the native-command
        // extension the stream is synchronised to keep the event from completing while the kernel still accesses
        // its buffers. A native command's event covers the work it enqueues, so that path needs no wait.
        res = cuStreamSynchronize(cu_stream);
        if (res != CUDA_SUCCESS) {
            throw_cuda_error(res, "cuStreamSynchronize for '" + state->kernel_name + "' with " + launch_shape());
        }
#endif
    });
}

}  // namespace sycl
}  // namespace cldnn
