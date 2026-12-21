// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#include "sycl_ptx_kernel.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <regex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../sycl_common.hpp"
#include "../sycl_memory.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "openvino/core/except.hpp"

namespace cldnn {
namespace sycl {

namespace {

// CUDA launch limits. They are the same for every compute capability (CUDA Programming Guide, "Technical
// Specifications per Compute Capability"), so they are not queried from the device.
constexpr unsigned int CUDA_MAX_BLOCK_Z = 64;
constexpr unsigned int CUDA_MAX_BLOCK_THREADS = 1024;
constexpr unsigned int CUDA_MAX_GRID_X = 2147483647U;
constexpr unsigned int CUDA_MAX_GRID_YZ = 65535;

// The block size a register-capped module is compiled for (CU_JIT_THREADS_PER_BLOCK) to run `block_threads` work-items:
// the next power of two, within CUDA_MAX_BLOCK_THREADS. A larger block than that is passed through unchanged, so that
// the launch still fails with its own size in the message.
unsigned int capped_block_threads(unsigned int block_threads) {
    unsigned int threads = 1;
    while (threads < block_threads && threads < CUDA_MAX_BLOCK_THREADS) {
        threads <<= 1;
    }
    return std::max(threads, block_threads);
}

// How a launch places the work-groups on the CUDA grid axes, which cap y and z at 65535. OpenCL has no query for the
// number of work-groups, so kernel selection cannot avoid such counts, and the launch moves them to x by renaming the
// special registers in the PTX (see rewrite_special_registers). The block is not remapped: dimension d of a work-group
// always runs on block axis d, and a local size beyond the CUDA block limits, which the device reports through
// CL_DEVICE_MAX_WORK_ITEM_SIZES, is refused (see choose_cuda_dispatch).
enum class grid_layout : uint8_t {
    plain,     // work-group dimension d on axis d
    swap_x_y,  // work-group dimensions 0 and 1 exchanged
    swap_x_z,  // work-group dimensions 0 and 2 exchanged
};
constexpr size_t grid_layout_count = 3;
static_assert(grid_layout_count == ptx_program::layout_count, "ptx_program::layout_count has to cover every grid layout");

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

// The text CUDA gives for an error code, or "unknown error" for a code it has no text for.
const char* cuda_error_string(CUresult result) {
    const char* text = nullptr;
    if (cuGetErrorString(result, &text) != CUDA_SUCCESS || text == nullptr) {
        return "unknown error";
    }
    return text;
}

// Throws for a CUDA call that failed; `what` names the call and what it was for.
[[noreturn]] void throw_cuda_error(CUresult result, const std::string& what) {
    OPENVINO_THROW("[GPU] ", what, " failed with CUDA error ", static_cast<int>(result), ": ", cuda_error_string(result));
}

// Makes `ctx` current on this thread for its lifetime and restores the thread's previous context afterwards.
// Nothing is pushed when `ctx` is null or already current.
class scoped_cuda_context {
public:
    // Throws if `ctx` cannot be made current, so that nothing is loaded or looked up in another context. `what` names
    // what the context is made current for, in the error.
    scoped_cuda_context(CUcontext ctx, const std::string& what) {
        const CUresult r = enter(ctx);
        if (r != CUDA_SUCCESS) {
            throw_cuda_error(r, std::string(_failed_call) + " for " + what);
        }
    }
    // For cleanup paths, which must not throw: result() tells whether `ctx` is current, and failed_call() names the
    // call that failed if it is not.
    scoped_cuda_context(CUcontext ctx, std::nothrow_t) {
        _result = enter(ctx);
    }
    ~scoped_cuda_context() {
        if (_pushed) {
            // A destructor cannot throw. A failed pop leaves `ctx` current on this thread; the log reports it.
            CUcontext popped = nullptr;
            const CUresult r = cuCtxPopCurrent(&popped);
            if (r != CUDA_SUCCESS) {
                GPU_DEBUG_LOG << "[GPU] cuCtxPopCurrent failed: " << cuda_error_string(r) << std::endl;
            }
        }
    }
    scoped_cuda_context(const scoped_cuda_context&) = delete;
    scoped_cuda_context& operator=(const scoped_cuda_context&) = delete;

    CUresult result() const {
        return _result;
    }
    const char* failed_call() const {
        return _failed_call;
    }

private:
    // Pushes `ctx` unless it is null or already current; on failure records the call that failed and returns its error.
    CUresult enter(CUcontext ctx) {
        if (ctx == nullptr) {
            return CUDA_SUCCESS;
        }
        CUcontext current = nullptr;
        CUresult r = cuCtxGetCurrent(&current);
        if (r != CUDA_SUCCESS) {
            _failed_call = "cuCtxGetCurrent";
            return r;
        }
        if (current == ctx) {
            return CUDA_SUCCESS;
        }
        r = cuCtxPushCurrent(ctx);
        if (r != CUDA_SUCCESS) {
            _failed_call = "cuCtxPushCurrent";
            return r;
        }
        _pushed = true;
        return CUDA_SUCCESS;
    }

    bool _pushed = false;
    const char* _failed_call = "";
    CUresult _result = CUDA_SUCCESS;
};

}  // anonymous namespace

cuda_module::~cuda_module() {
    // A destructor cannot throw, so failures are logged.
    if (cu_module) {
        scoped_cuda_context guard(cu_context, std::nothrow);
        if (guard.result() != CUDA_SUCCESS) {
            // cuModuleUnload unloads from the current context, so it is not called from another one; the module is
            // freed when its context is destroyed instead.
            GPU_DEBUG_LOG << "[GPU] " << guard.failed_call() << " failed, so the CUDA module is not unloaded: " << cuda_error_string(guard.result())
                          << std::endl;
        } else {
            const CUresult r = cuModuleUnload(cu_module);
            if (r != CUDA_SUCCESS) {
                GPU_DEBUG_LOG << "[GPU] cuModuleUnload failed: " << cuda_error_string(r) << std::endl;
            }
        }
        cu_module = nullptr;
    }
    if (primary_ctx_device >= 0) {
        const CUresult r = cuDevicePrimaryCtxRelease(static_cast<CUdevice>(primary_ctx_device));
        if (r != CUDA_SUCCESS) {
            GPU_DEBUG_LOG << "[GPU] cuDevicePrimaryCtxRelease failed: " << cuda_error_string(r) << std::endl;
        }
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

// Size of the buffer the JIT writes its error log (the ptxas messages) into when a module fails to load.
constexpr size_t jit_error_log_size = 64 * 1024;

// Loads `ptx` as a module. A non-zero `min_threads` tells the JIT the block size the kernels launch with
// (CU_JIT_THREADS_PER_BLOCK), so that ptxas keeps their registers within what that many work-items can share.
// `requested_by` names the kernel that asked for the module in error messages. A failure to load includes the JIT's
// error log, as a failed clBuildProgram includes its build log: the CUDA error code alone (CUDA_ERROR_INVALID_PTX, say)
// does not say which kernel or instruction ptxas rejected.
std::shared_ptr<cuda_module> load_cuda_module(const std::string& ptx, unsigned int min_threads, const std::string& requested_by) {
    // CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES takes the buffer size as its value and is overwritten with the bytes written.
    std::vector<char> error_log(jit_error_log_size, '\0');
    std::vector<CUjit_option> options = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    std::vector<void*> values = {error_log.data(), reinterpret_cast<void*>(static_cast<uintptr_t>(error_log.size()))};
    if (min_threads != 0) {
        options.push_back(CU_JIT_THREADS_PER_BLOCK);
        values.push_back(reinterpret_cast<void*>(static_cast<uintptr_t>(min_threads)));
    }
    // Allocate the owner before loading, so nothing can throw between loading the module and handing it over;
    // any later failure leaves the module to the owner's destructor.
    auto module = std::make_shared<cuda_module>();
    CUmodule mod = nullptr;
    const CUresult load_res = cuModuleLoadDataEx(&mod, ptx.c_str(), static_cast<unsigned int>(options.size()), options.data(), values.data());
    if (load_res != CUDA_SUCCESS) {
        error_log.back() = '\0';
        std::string what = "cuModuleLoadDataEx for kernel '" + requested_by + "'";
        if (min_threads != 0) {
            what += " with CU_JIT_THREADS_PER_BLOCK " + std::to_string(min_threads);
        }
        if (error_log[0] != '\0') {
            what += " (JIT error log: " + std::string(error_log.data()) + ")";
        }
        throw_cuda_error(load_res, what);
    }
    module->cu_module = mod;

    // The module is unloaded from the context current here (ptx_program::context(), which the caller makes current). A
    // primary context is retained so that it outlives the module even if the SYCL runtime releases it first; unloading
    // from a released primary context fails with CUDA_ERROR_CONTEXT_IS_DESTROYED. Other contexts cannot be retained.
    // A failure here throws, and the module's destructor unloads it from the context it was loaded into, still current.
    CUcontext ctx = nullptr;
    CUresult r = cuCtxGetCurrent(&ctx);
    if (r != CUDA_SUCCESS) {
        throw_cuda_error(r, "cuCtxGetCurrent for the module of kernel '" + requested_by + "'");
    }
    module->cu_context = ctx;
    CUdevice dev = 0;
    r = cuCtxGetDevice(&dev);
    if (r != CUDA_SUCCESS) {
        throw_cuda_error(r, "cuCtxGetDevice for the module of kernel '" + requested_by + "'");
    }
    CUcontext primary = nullptr;
    r = cuDevicePrimaryCtxRetain(&primary, dev);
    if (r != CUDA_SUCCESS) {
        throw_cuda_error(r, "cuDevicePrimaryCtxRetain for the module of kernel '" + requested_by + "'");
    }
    if (primary == ctx) {
        module->primary_ctx_device = static_cast<int>(dev);
    } else {
        r = cuDevicePrimaryCtxRelease(dev);
        if (r != CUDA_SUCCESS) {
            throw_cuda_error(r, "cuDevicePrimaryCtxRelease for the module of kernel '" + requested_by + "'");
        }
    }
    return module;
}

// Looks up `kernel_name` in `module`.
std::shared_ptr<cuda_function> get_cuda_function(const std::shared_ptr<cuda_module>& module, const std::string& kernel_name) {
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

    // A launch can request only up to 48 KB of shared memory, static and dynamic together, unless the function opts in
    // to more. Opt in to all the device allows (163 KB on A100), so that a launch fails only when the device cannot
    // hold its __local arguments at all.
    int max_dynamic_shared_bytes = 0;
    r = cuFuncGetAttribute(&max_dynamic_shared_bytes, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, func);
    if (r != CUDA_SUCCESS) {
        throw_cuda_error(r, "cuFuncGetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES) for '" + kernel_name + "'");
    }
    CUdevice device = 0;
    r = cuCtxGetDevice(&device);
    if (r != CUDA_SUCCESS) {
        throw_cuda_error(r, "cuCtxGetDevice for '" + kernel_name + "'");
    }
    int optin_shared_bytes = 0;
    r = cuDeviceGetAttribute(&optin_shared_bytes, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device);
    if (r != CUDA_SUCCESS) {
        throw_cuda_error(r, "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_BLOCK_OPTIN) for '" + kernel_name + "'");
    }
    if (optin_shared_bytes - static_shared_bytes > max_dynamic_shared_bytes) {
        r = cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, optin_shared_bytes - static_shared_bytes);
        if (r != CUDA_SUCCESS) {
            throw_cuda_error(r, "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES) for '" + kernel_name + "'");
        }
        max_dynamic_shared_bytes = optin_shared_bytes - static_shared_bytes;
    }

    auto function = std::make_shared<cuda_function>();
    function->module = module;
    function->cu_function = func;
    function->max_threads_per_block = max_threads;
    function->static_shared_bytes = static_shared_bytes;
    function->max_dynamic_shared_bytes = max_dynamic_shared_bytes;
    return function;
}

// The end of the decimal number that starts at text[pos], or pos if none does.
size_t skip_digits(const std::string& text, size_t pos) {
    while (pos < text.size() && std::isdigit(static_cast<unsigned char>(text[pos]))) {
        ++pos;
    }
    return pos;
}

// NVVM maps OpenCL work-item functions to %envreg special registers that the OpenCL runtime sets up before a launch.
// cuLaunchKernel never sets them, so they hold garbage when the kernel is launched through CUDA. The encoding, as found
// in NVVM-generated PTX:
//     %envreg0-2  global_work_offset[0-2]  (the get_global_id offset addend)
//     %envreg3-5  global_work_offset[0-2]  (the get_group_id offset addend)
//     %envreg6-8  num_groups[0-2]          (get_global_size / get_num_groups)
//     %envreg9    work_dim                 (get_work_dim)
// The offsets are always 0 in OpenVINO and the group counts are what cuLaunchKernel puts in %nctaid, so
// rewrite_special_registers makes %envreg0-5 0, %envreg6-8 the %nctaid register of the grid axis each work-group
// dimension runs on, and %envreg9 3 (see work_dim_register), in the text ptx_program loads; the PTX the kernel cache
// stores is left as clBuildProgram produced it. ptx_program refuses PTX that reads any other %envreg (unset_envregs).

constexpr char envreg_prefix[] = "%envreg";
constexpr size_t envreg_prefix_len = sizeof(envreg_prefix) - 1;
// The first of the %envreg registers that hold the group counts, and the one that holds the work dimension.
constexpr size_t envreg_num_groups = 6;
constexpr size_t envreg_work_dim = 9;

// %envreg9, which NVVM reads for get_work_dim(), becomes 3, the rank kernel_selector dispatches with
// (sycl_ptx_kernel::launch refuses the kernels that read it with any other rank).
constexpr char work_dim_register[] = "%envreg9";
constexpr char work_dim_value[] = "3";

// The number of the %envreg register ptx[pos, end), where end is the end of its whole name (so that %envreg90 is not
// taken for %envreg9), if it is one of %envreg0 to %envreg9, which rewrite_special_registers maps; nullopt otherwise.
std::optional<size_t> envreg_index(const std::string& ptx, size_t pos, size_t end) {
    if (end != pos + envreg_prefix_len + 1) {
        return std::nullopt;
    }
    return static_cast<size_t>(ptx[pos + envreg_prefix_len] - '0');
}

// A %envreg register whose value no launch sets: its whole name and where it starts in the PTX.
struct envreg_use {
    std::string name;
    size_t pos;
};

// The %envreg registers of `ptx` whose value no launch sets, in order: %envreg9, which rewrite_special_registers
// replaces with the rank it assumes, and any register it does not map.
std::vector<envreg_use> unset_envregs(const std::string& ptx) {
    std::vector<envreg_use> unset;
    for (size_t pos = ptx.find(envreg_prefix); pos != std::string::npos; pos = ptx.find(envreg_prefix, pos)) {
        const size_t end = skip_digits(ptx, pos + envreg_prefix_len);
        const auto index = envreg_index(ptx, pos, end);
        if (!index || *index == envreg_work_dim) {
            unset.push_back({ptx.substr(pos, end - pos), pos});
        }
        pos = end;
    }
    return unset;
}

// The PTX to load for a grid layout, in one pass: %envreg0-9 replaced as above, and %ctaid/%nctaid renamed to the grid
// axes the layout puts the work-group dimensions on. NVVM expands every work-group built-in into reads of these
// registers at the call site, so the renaming reaches all of them.
std::string rewrite_special_registers(const std::string& ptx, grid_layout layout) {
    static constexpr std::array<char, 3> axis_suffix = {'x', 'y', 'z'};
    static constexpr std::array<std::string_view, 2> block_index_prefixes = {"%ctaid.", "%nctaid."};
    // grid_axis[d] is the CUDA grid axis that carries work-group dimension d.
    std::array<size_t, 3> grid_axis = {0, 1, 2};
    if (layout == grid_layout::swap_x_y) {
        std::swap(grid_axis[0], grid_axis[1]);
    } else if (layout == grid_layout::swap_x_z) {
        std::swap(grid_axis[0], grid_axis[2]);
    }

    std::string out;
    out.reserve(ptx.size());
    // ptx[0, copied) is in `out`: the text between two replacements is appended in one piece.
    size_t copied = 0;
    for (size_t pos = ptx.find('%'); pos != std::string::npos; pos = ptx.find('%', pos + 1)) {
        if (ptx.compare(pos, envreg_prefix_len, envreg_prefix) == 0) {
            const size_t end = skip_digits(ptx, pos + envreg_prefix_len);
            const auto index = envreg_index(ptx, pos, end);
            if (!index) {
                continue;
            }
            out.append(ptx, copied, pos - copied);
            if (*index < envreg_num_groups) {
                out += '0';
            } else if (*index < envreg_work_dim) {
                out += "%nctaid.";
                out += axis_suffix[grid_axis[*index - envreg_num_groups]];
            } else {
                out += work_dim_value;
            }
            copied = end;
            continue;
        }
        // The leading '%' keeps the prefixes apart: '%ctaid.' never matches inside '%nctaid.'.
        for (const std::string_view prefix : block_index_prefixes) {
            const size_t len = prefix.size();
            if (pos + len >= ptx.size() || ptx.compare(pos, len, prefix) != 0) {
                continue;
            }
            const auto suffix = std::find(axis_suffix.begin(), axis_suffix.end(), ptx[pos + len]);
            if (suffix != axis_suffix.end()) {
                out.append(ptx, copied, pos + len - copied);
                out += axis_suffix[grid_axis[static_cast<size_t>(suffix - axis_suffix.begin())]];
                copied = pos + len + 1;
            }
            break;
        }
    }
    out.append(ptx, copied, std::string::npos);
    return out;
}

// `text` with every character that is special in a regular expression escaped.
std::string regex_escape(const std::string& text) {
    static const std::regex special(R"([.^$|()\[\]{}*+?\\])");
    return std::regex_replace(text, special, R"(\$&)");
}

// A .entry definition of the PTX: its name, its parameter list, the work-group size it requires and where its body is.
struct ptx_entry {
    std::string name;
    std::vector<std::string> params;  // one declaration per parameter, in order
    // The block its .reqntid directive requires (reqd_work_group_size), in OpenCL dimension order, or all 0 for none.
    std::array<size_t, 3> required_local_size = {0, 0, 0};
    size_t params_open = 0;   // index of the '(' that opens the parameter list
    size_t params_close = 0;  // index of the ')' that closes it
    size_t body_open = 0;     // index of the '{' that opens the body
    size_t body_close = 0;    // index of the '}' that closes it
};

// \s and [\w.$] as std::regex has them, with the characters of the C locale, for parse_ptx_entries.
bool is_ptx_space(char c) {
    return std::isspace(static_cast<unsigned char>(c)) != 0;
}
bool is_ptx_name_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_' || c == '.' || c == '$';
}

// The .entry definitions of `ptx`, in order: '.entry', white space, the name ([\w.$]+), optional white space and the
// parameter list in parentheses. A parameter list holds no ')', so it ends at the first one after '.entry name(';
// parameters are separated by ',', which no declaration contains. A body can hold nested blocks (call sequences), so it
// ends at the brace that balances its opening one.
//
// The PTX is scanned by hand rather than with std::regex: libstdc++ matches a repetition such as [^)]* with one
// recursive call per character, so a parameter list of a few hundred parameters overflowed the stack of a build thread
// (from 388 parameters on the 4 MB of a oneTBB worker), and the NVIDIA OpenCL compiler accepts up to 4095.
std::vector<ptx_entry> parse_ptx_entries(const std::string& ptx) {
    static constexpr char keyword[] = ".entry";
    static constexpr size_t keyword_len = sizeof(keyword) - 1;
    std::vector<ptx_entry> entries;
    for (size_t pos = ptx.find(keyword); pos != std::string::npos;) {
        size_t i = pos + keyword_len;
        const size_t space_begin = i;
        while (i < ptx.size() && is_ptx_space(ptx[i])) {
            ++i;
        }
        const size_t name_begin = i;
        while (i < ptx.size() && is_ptx_name_char(ptx[i])) {
            ++i;
        }
        const size_t name_end = i;
        while (i < ptx.size() && is_ptx_space(ptx[i])) {
            ++i;
        }
        const size_t list_close = i < ptx.size() && ptx[i] == '(' ? ptx.find(')', i + 1) : std::string::npos;
        // A '.entry' that does not go on so is no definition; the scan resumes after its first character.
        if (name_begin == space_begin || name_end == name_begin || list_close == std::string::npos) {
            pos = ptx.find(keyword, pos + 1);
            continue;
        }

        ptx_entry entry;
        entry.name = ptx.substr(name_begin, name_end - name_begin);
        entry.params_open = i;
        entry.params_close = list_close;
        const std::string params = ptx.substr(i + 1, list_close - i - 1);
        // An empty list ('.entry name()', possibly with white space) is no parameter, not one empty one.
        size_t start = 0;
        while (params.find_first_not_of(" \t\r\n") != std::string::npos) {
            const size_t comma = params.find(',', start);
            entry.params.push_back(params.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
            if (comma == std::string::npos) {
                break;
            }
            start = comma + 1;
        }
        const size_t definition_end = list_close + 1;
        entry.body_open = ptx.find('{', definition_end);
        OPENVINO_ASSERT(entry.body_open != std::string::npos, "[GPU] PTX entry point '", entry.name, "' has no body");
        // The performance directives come between the parameter list and the body. NVVM writes reqd_work_group_size as
        // .reqntid nx, ny, nz, and PTX lets a directive leave out the trailing dimensions, which are then 1.
        static constexpr char reqntid[] = ".reqntid";
        const size_t reqntid_pos = ptx.find(reqntid, definition_end);
        if (reqntid_pos != std::string::npos && reqntid_pos < entry.body_open) {
            size_t i = reqntid_pos + sizeof(reqntid) - 1;
            entry.required_local_size = {1, 1, 1};
            for (size_t d = 0; d < 3; ++d) {
                while (i < entry.body_open && is_ptx_space(ptx[i])) {
                    ++i;
                }
                if (d > 0) {
                    if (i >= entry.body_open || ptx[i] != ',') {
                        break;
                    }
                    ++i;
                    while (i < entry.body_open && is_ptx_space(ptx[i])) {
                        ++i;
                    }
                }
                const size_t digits_begin = i;
                size_t value = 0;
                while (i < entry.body_open && std::isdigit(static_cast<unsigned char>(ptx[i])) && value <= CUDA_MAX_BLOCK_THREADS) {
                    value = value * 10 + static_cast<size_t>(ptx[i] - '0');
                    ++i;
                }
                OPENVINO_ASSERT(i != digits_begin && value != 0 && value <= CUDA_MAX_BLOCK_THREADS,
                                "[GPU] PTX entry point '",
                                entry.name,
                                "' has a malformed .reqntid directive");
                entry.required_local_size[d] = value;
            }
        }
        int depth = 0;
        for (entry.body_close = entry.body_open; entry.body_close < ptx.size(); ++entry.body_close) {
            if (ptx[entry.body_close] == '{') {
                ++depth;
            } else if (ptx[entry.body_close] == '}' && --depth == 0) {
                break;
            }
        }
        OPENVINO_ASSERT(entry.body_close < ptx.size(), "[GPU] PTX entry point '", entry.name, "' has an unterminated body");
        entries.push_back(std::move(entry));
        pos = ptx.find(keyword, definition_end);
    }
    return entries;
}

// NVVM declares a __local pointer parameter as '.param .u64 .ptr .shared .align N name', or without the '.align N'.
// cuModuleLoadData refuses that decoration, so add_dynamic_shared_base removes it from the text ptx_program loads; the
// PTX ptx_program keeps and the kernel cache stores holds it, for local_param_alignment to read.
constexpr char local_decoration[] = " .ptr .shared";
constexpr char align_decoration[] = " .align ";

// The alignment of a parameter declaration NVVM marks as a __local pointer: the N of its '.align N', or 128, the
// largest alignment an OpenCL type needs (double16, long16), without one. 0 for any other parameter.
uint32_t local_param_alignment(const std::string& param) {
    const size_t pos = param.find(local_decoration);
    if (pos == std::string::npos) {
        return 0;
    }
    const size_t align = pos + sizeof(local_decoration) - 1;
    if (param.compare(align, sizeof(align_decoration) - 1, align_decoration) != 0) {
        return 128;
    }
    const size_t digits = align + sizeof(align_decoration) - 1;
    const size_t end = skip_digits(param, digits);
    return end == digits ? 128U : static_cast<uint32_t>(std::stoul(param.substr(digits, end - digits)));
}

// Size in bytes of the parameter a declaration declares, which is what cuLaunchKernel copies for it, or 0 if the
// declaration has a form this does not read. NVVM declares a scalar or a pointer with its type ('.param .u32 name',
// '.param .u64 .ptr .global .align 4 name') and a by-value vector or struct as a byte array
// ('.param .align 16 .b8 name[16]'): the first type is the element type, and a trailing '[N]' makes it N elements.
uint32_t param_size(const std::string& param) {
    static const std::regex type_re(R"(\.(?:b|u|s|f|bf)(8|16|32|64|128)(x2)?(?![\w$]))");
    static const std::regex array_re(R"(\[\s*(\d{1,9})\s*\]\s*$)");
    std::smatch type;
    if (!std::regex_search(param, type, type_re)) {
        return 0;
    }
    uint64_t size = std::stoul(type[1].str()) / 8 * (type[2].matched ? 2 : 1);
    std::smatch array;
    if (std::regex_search(param, array, array_re)) {
        size *= std::stoull(array[1].str());
    }
    return size <= UINT32_MAX ? static_cast<uint32_t>(size) : 0U;
}

// Name of the dynamic shared memory that add_dynamic_shared_base declares, and of the registers that hold its address.
constexpr char dynamic_shared_symbol[] = "ov_nv_dyn_smem";
constexpr char dynamic_shared_reg64[] = "%ov_nv_dsm";
constexpr char dynamic_shared_reg32[] = "%ov_nv_dsm32";

// `params`, a parameter list, with the __local decoration (local_decoration and its '.align N') removed.
std::string remove_local_decorations(std::string params) {
    static constexpr size_t decoration_len = sizeof(local_decoration) - 1;
    static constexpr size_t align_len = sizeof(align_decoration) - 1;
    for (size_t pos = params.find(local_decoration); pos != std::string::npos; pos = params.find(local_decoration, pos)) {
        size_t end = pos + decoration_len;
        if (params.compare(end, align_len, align_decoration) == 0) {
            end = skip_digits(params, end + align_len);
        }
        params.erase(pos, end - pos);
    }
    return params;
}

// Makes the __local parameters of every entry point offsets into the dynamic shared memory. NVVM reads a __local
// parameter as an address in the .shared window, and which address the dynamic shared memory starts at is not
// specified by CUDA (in practice right after the static .shared variables). So the PTX declares the dynamic shared
// memory as an .extern .shared array, aligned for every __local parameter, and each entry point adds its address to
// the value of each __local parameter right where it loads it; the launch then passes offsets from 0
// (build_kernel_params). NVVM loads a parameter only with ld.param; any other reference to a __local parameter is
// refused rather than left to read a wrong address. The parameter lists of those entry points lose the __local
// decoration, which cuModuleLoadData refuses; PTX only allows it on entry point parameters, so no other text holds it.
// `entries` are the entry points of `ptx` (parse_ptx_entries). Returns the PTX to load, `ptx` itself when no entry
// point has a __local parameter.
std::string add_dynamic_shared_base(const std::string& ptx, const std::vector<ptx_entry>& entries) {
    uint32_t max_alignment = 0;
    std::string out;
    size_t copied = 0;
    for (const auto& entry : entries) {
        static const std::regex param_name_re(R"(([\w.$]+)\s*$)");
        std::vector<std::string> local_names;
        for (const auto& param : entry.params) {
            const uint32_t alignment = local_param_alignment(param);
            if (alignment == 0) {
                continue;
            }
            max_alignment = std::max(max_alignment, alignment);
            std::smatch m;
            OPENVINO_ASSERT(std::regex_search(param, m, param_name_re),
                            "[GPU] PTX entry point '",
                            entry.name,
                            "' has a __local parameter without a name: ",
                            param);
            local_names.push_back(m[1].str());
        }
        if (local_names.empty()) {
            continue;
        }

        std::string body = ptx.substr(entry.body_open + 1, entry.body_close - entry.body_open - 1);
        for (const auto& name : local_names) {
            const std::string escaped = regex_escape(name);
            const std::regex load_re(R"(ld\.param\.[usb](32|64)\s+(%[\w$]+)\s*,\s*\[)" + escaped + R"(\]\s*;)");
            const std::regex use_re(escaped + R"((?![\w$]))");
            const auto uses = std::distance(std::sregex_iterator(body.begin(), body.end(), use_re), std::sregex_iterator());
            std::string rewritten;
            size_t last = 0;
            std::ptrdiff_t loads = 0;
            for (std::sregex_iterator it(body.begin(), body.end(), load_re), end; it != end; ++it, ++loads) {
                const size_t load_end = static_cast<size_t>(it->position() + it->length());
                rewritten.append(body, last, load_end - last);
                const std::string reg = (*it)[2].str();
                if ((*it)[1].str() == "64") {
                    rewritten += "\n\tadd.s64 \t" + reg + ", " + reg + ", " + dynamic_shared_reg64 + ";";
                } else {
                    rewritten += "\n\tadd.s32 \t" + reg + ", " + reg + ", " + dynamic_shared_reg32 + ";";
                }
                last = load_end;
            }
            rewritten.append(body, last, std::string::npos);
            OPENVINO_ASSERT(loads == uses,
                            "[GPU] PTX entry point '",
                            entry.name,
                            "' uses its __local parameter ",
                            name,
                            " other than through ld.param, which the NVIDIA launch cannot relocate");
            body = std::move(rewritten);
        }

        out.append(ptx, copied, entry.params_open - copied);
        out += remove_local_decorations(ptx.substr(entry.params_open, entry.params_close - entry.params_open));
        out.append(ptx, entry.params_close, entry.body_open + 1 - entry.params_close);
        out += std::string("\n\t.reg .b64 \t") + dynamic_shared_reg64 + ";\n\t.reg .b32 \t" + dynamic_shared_reg32 + ";\n\tmov.u64 \t" + dynamic_shared_reg64 +
               ", " + dynamic_shared_symbol + ";\n\tcvt.u32.u64 \t" + dynamic_shared_reg32 + ", " + dynamic_shared_reg64 + ";";
        out += body;
        copied = entry.body_close;
    }
    if (max_alignment == 0) {
        return ptx;
    }
    out.append(ptx, copied, std::string::npos);

    // Declared at module scope, after the header directives that have to come first.
    const size_t address_size = out.find(".address_size");
    const size_t line_end = address_size == std::string::npos ? std::string::npos : out.find('\n', address_size);
    OPENVINO_ASSERT(line_end != std::string::npos, "[GPU] PTX has no .address_size directive");
    out.insert(line_end + 1,
               std::string("\n.extern .shared .align ") + std::to_string(std::max<uint32_t>(max_alignment, 16)) + " .b8 " + dynamic_shared_symbol + "[];\n");
    return out;
}

}  // anonymous namespace

ptx_program::ptx_program(std::string ptx, int cu_device) : _ptx(std::move(ptx)), _cu_device(cu_device) {
    // The two passes over the whole PTX: the entry points, then the %envreg registers unset_envregs returns.
    const auto entries = parse_ptx_entries(_ptx);
    for (const auto& entry : entries) {
        _entry_points.push_back(entry.name);
        auto& alignments = _local_alignments[entry.name];
        auto& sizes = _param_sizes[entry.name];
        for (const auto& param : entry.params) {
            alignments.push_back(local_param_alignment(param));
            sizes.push_back(param_size(param));
            _has_local_params = _has_local_params || alignments.back() != 0;
        }
        if (entry.required_local_size[0] != 0) {
            _required_local_sizes[entry.name] = entry.required_local_size;
        }
    }

    // The registers unset_envregs returns: %envreg9 (get_work_dim(), see work_dim_register), whose entry points
    // sycl_ptx_kernel::launch runs with three-dimensional NDRanges only, and any other, which the mapping does not
    // know. cuLaunchKernel sets no %envreg, so a kernel that read one of those would compute with whatever the register
    // holds; such PTX is refused instead, naming the register: a build fails before kernels_cache stores the PTX, and a
    // cached binary fails when it loads. A register outside every entry point body is in a .func, which any entry point
    // may call, so it counts against all of them.
    bool func_reads_work_dim = false;
    for (const auto& use : unset_envregs(_ptx)) {
        const auto entry = std::find_if(entries.begin(), entries.end(), [&use](const ptx_entry& e) {
            return e.body_open < use.pos && use.pos < e.body_close;
        });
        const bool in_entry = entry != entries.end();
        OPENVINO_ASSERT(use.name == work_dim_register,
                        "[GPU] PTX ",
                        in_entry ? "entry point '" + entry->name + "'" : std::string("function"),
                        " reads ",
                        use.name,
                        ", which a CUDA launch does not set: only %envreg0-9 are mapped",
                        " (rewrite_special_registers)");
        if (in_entry) {
            _work_dim_entry_points.insert(entry->name);
        } else {
            func_reads_work_dim = true;
        }
    }
    if (func_reads_work_dim) {
        _work_dim_entry_points.insert(_entry_points.begin(), _entry_points.end());
    }

    // The primary context is the one the SYCL CUDA backend runs the device's queues in. Retaining it needs no current
    // context, and keeps it alive for the modules loaded into it (see context()). Done last, so that nothing after it
    // can throw and leak the reference.
    CUcontext context = nullptr;
    const CUresult r = cuDevicePrimaryCtxRetain(&context, static_cast<CUdevice>(_cu_device));
    if (r != CUDA_SUCCESS) {
        throw_cuda_error(r, "cuDevicePrimaryCtxRetain for CUDA device " + std::to_string(_cu_device));
    }
    _cu_context = context;
}

ptx_program::~ptx_program() {
    // The modules are members, destroyed after this body; each retains the primary context itself while it is loaded.
    // A destructor cannot throw, so a failure is logged.
    const CUresult r = cuDevicePrimaryCtxRelease(static_cast<CUdevice>(_cu_device));
    if (r != CUDA_SUCCESS) {
        GPU_DEBUG_LOG << "[GPU] cuDevicePrimaryCtxRelease for CUDA device " << _cu_device << " failed: " << cuda_error_string(r) << std::endl;
    }
}

const std::vector<uint32_t>& ptx_program::local_param_alignments(const std::string& kernel_name) const {
    static const std::vector<uint32_t> none;
    const auto it = _local_alignments.find(kernel_name);
    return it != _local_alignments.end() ? it->second : none;
}

const std::vector<uint32_t>& ptx_program::param_sizes(const std::string& kernel_name) const {
    static const std::vector<uint32_t> none;
    const auto it = _param_sizes.find(kernel_name);
    return it != _param_sizes.end() ? it->second : none;
}

bool ptx_program::reads_work_dim(const std::string& kernel_name) const {
    return _work_dim_entry_points.count(kernel_name) != 0;
}

std::array<size_t, 3> ptx_program::required_local_size(const std::string& kernel_name) const {
    const auto it = _required_local_sizes.find(kernel_name);
    return it != _required_local_sizes.end() ? it->second : std::array<size_t, 3>{0, 0, 0};
}

std::string ptx_program::load_text(size_t layout_idx) const {
    // add_dynamic_shared_base runs first, on _ptx itself, because the entry point positions it edits are those
    // parse_ptx_entries finds in _ptx. It changes only the __local parameters and their loads, none of the registers
    // rewrite_special_registers rewrites, so running it first does not change what rewrite_special_registers does.
    const auto layout = static_cast<grid_layout>(layout_idx);
    if (!_has_local_params) {
        return rewrite_special_registers(_ptx, layout);
    }
    return rewrite_special_registers(add_dynamic_shared_base(_ptx, parse_ptx_entries(_ptx)), layout);
}

std::shared_ptr<cuda_module> ptx_program::module(size_t layout_idx, const std::string& requested_by) {
    OPENVINO_ASSERT(layout_idx < layout_count, "[GPU] Invalid work-group layout index ", layout_idx, " for kernel '", requested_by, "'");
    std::call_once(_module_once[layout_idx], [&]() {
        _modules[layout_idx] = load_cuda_module(load_text(layout_idx), 0, requested_by);
    });
    return _modules[layout_idx];
}

std::shared_ptr<cuda_module> ptx_program::capped_module(size_t layout_idx, unsigned int block_threads, const std::string& requested_by) {
    std::lock_guard<std::mutex> lock(_capped_mutex);
    auto& capped = _capped_modules[{layout_idx, block_threads}];
    if (!capped) {
        // Unlike the plain module, which kernel_builder loads when the batch is built, this one JIT-compiles the whole
        // batch again at launch time, so it is logged.
        GPU_DEBUG_LOG << "[GPU] JIT-compiling the PTX module of kernel '" << requested_by << "' for " << block_threads
                      << " work-items per work-group, grid layout " << layout_name(static_cast<grid_layout>(layout_idx)) << std::endl;
        capped = load_cuda_module(load_text(layout_idx), block_threads, requested_by);
    }
    return capped;
}

ptx_kernel_state::ptx_kernel_state(std::shared_ptr<ptx_program> program, std::string kernel_name)
    : program(std::move(program)),
      kernel_name(std::move(kernel_name)),
      local_alignments(this->program->local_param_alignments(this->kernel_name)),
      param_sizes(this->program->param_sizes(this->kernel_name)),
      param_count(local_alignments.size()),
      reads_work_dim(this->program->reads_work_dim(this->kernel_name)),
      required_local_size(this->program->required_local_size(this->kernel_name)) {}

std::shared_ptr<cuda_function> ptx_kernel_state::function_for_launch(size_t layout_idx, unsigned int block_threads) {
    OPENVINO_ASSERT(layout_idx < ptx_program::layout_count, "[GPU] Invalid work-group layout index ", layout_idx, " for kernel '", kernel_name, "'");
    // launch() calls this on the submitting thread, which need not have the device's context current, so the module
    // loads and the function lookups make it current. If it cannot be made current, the guard throws rather than load
    // into another context, and std::call_once leaves the lookup to the next launch. A launch that finds its function
    // already looked up makes no CUDA call here.
    std::call_once(_function_once[layout_idx], [&]() {
        scoped_cuda_context guard(program->context(), "kernel '" + kernel_name + "'");
        _functions[layout_idx] = get_cuda_function(program->module(layout_idx, kernel_name), kernel_name);
    });
    const auto& plain = _functions[layout_idx];
    if (block_threads <= static_cast<unsigned int>(plain->max_threads_per_block)) {
        return plain;
    }

    // Lock order is always this state, then the program: the program never calls back into a kernel's state.
    // The capped module is compiled for the block size rounded up to a power of two: a module whose registers fit that
    // many work-items fits every smaller block, and the whole batch is JIT-compiled again per capped module, so this
    // bounds how many a program can load. The plain function already runs 256 work-items (see default_block_threads),
    // so in practice only 512 and 1024 occur, at the cost of a tighter register limit for the block sizes in between.
    const unsigned int capped_threads = capped_block_threads(block_threads);
    std::lock_guard<std::mutex> lock(_capped_mutex);
    auto& capped = _capped_functions[{layout_idx, capped_threads}];
    if (!capped) {
        scoped_cuda_context guard(program->context(), "kernel '" + kernel_name + "'");
        capped = get_cuda_function(program->capped_module(layout_idx, capped_threads, kernel_name), kernel_name);
    }

    if (block_threads > static_cast<unsigned int>(capped->max_threads_per_block)) {
        OPENVINO_THROW("[GPU] Kernel '",
                       kernel_name,
                       "' cannot be launched with ",
                       block_threads,
                       " work-items per work-group: the CUDA function allows at most ",
                       plain->max_threads_per_block,
                       ", and ",
                       capped->max_threads_per_block,
                       " when compiled for ",
                       capped_threads,
                       " work-items per work-group");
    }
    return capped;
}

void sycl_ptx_kernel::prepare() {
    // The plain grid layout is the one every launch uses unless its work-group count exceeds 65535 along dimension 1 or
    // 2, and a block within default_block_threads always fits its function, so a block size of 0 asks for that function
    // only. The swapped layouts and the register-capped modules stay on demand: which a model needs depends on the
    // shapes it runs.
    _state->function_for_launch(static_cast<size_t>(grid_layout::plain), 0);
}

namespace {

// How a launch puts the NDRange on the CUDA axes: the grid layout and the block and grid extents it gives.
struct cuda_dispatch {
    grid_layout layout = grid_layout::plain;
    unsigned int block[3] = {1, 1, 1};
    unsigned int grid[3] = {1, 1, 1};

    unsigned int block_threads() const {
        return block[0] * block[1] * block[2];
    }
    // An NDRange with a zero extent has no work-items. A block extent is never 0, so the grid tells.
    bool empty() const {
        return grid[0] == 0 || grid[1] == 0 || grid[2] == 0;
    }

    // For error messages: a kernel is launched with many shapes, and a failure is only reproducible with the one
    // that failed.
    std::string to_string() const {
        return "grid (" + std::to_string(grid[0]) + ", " + std::to_string(grid[1]) + ", " + std::to_string(grid[2]) + "), block (" + std::to_string(block[0]) +
               ", " + std::to_string(block[1]) + ", " + std::to_string(block[2]) + "), grid layout " + layout_name(layout);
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

// Chooses how the NDRange of `gws` and `lws` runs on the CUDA axes. `required_local_size` is the work-group size the
// kernel declares with reqd_work_group_size, or all 0 for none. `kernel_name` names the kernel in errors.
cuda_dispatch choose_cuda_dispatch(const std::vector<size_t>& gws,
                                   const std::vector<size_t>& lws,
                                   const std::array<size_t, 3>& required_local_size,
                                   const std::string& kernel_name) {
    // Work-group size and count per NDRange dimension, kept in size_t until they are checked against the CUDA limits
    // so that an extent of 2^32 + 1 cannot wrap to 1. Without a local size the block is chosen here, as the OpenCL
    // runtime would; a dimension the local size leaves out runs one work-item per block.
    size_t global_extent[3];
    size_t block_extent[3];
    size_t grid_extent[3];
    for (size_t d = 0; d < 3; ++d) {
        global_extent[d] = d < gws.size() ? gws[d] : 1;
        block_extent[d] = d < lws.size() ? lws[d] : 1;
        // A local size of 0 is invalid on every backend, and kernel_selector's CheckDispatchData() refuses it, so it is
        // refused here too rather than run as one work-item per block. Only an empty dimension may carry it: the launch
        // then has no work-items and runs nothing (see launch()), whatever its local size.
        if (block_extent[d] == 0) {
            if (global_extent[d] != 0) {
                OPENVINO_THROW("[GPU] Kernel '",
                               kernel_name,
                               "' cannot be launched: its local size is 0 in dimension ",
                               d,
                               ", whose global size is ",
                               global_extent[d]);
            }
            block_extent[d] = 1;
        }
        // NVVM forms the global size of a dimension as a 32-bit product (see nvidia/compat_common.cl), so a kernel
        // calling get_global_size() or get_global_linear_id() would see a wrapped value for a dimension of 2^31
        // work-items or more; the total number of work-items is not limited. Which kernels call them cannot be told
        // from the patched PTX, so every such launch is refused rather than left to compute wrong results.
        if (global_extent[d] >= (uint64_t{1} << 31)) {
            OPENVINO_THROW("[GPU] Kernel '",
                           kernel_name,
                           "' cannot be launched: its global size ",
                           global_extent[d],
                           " in dimension ",
                           d,
                           " exceeds the NVIDIA OpenCL work-item built-ins' supported range");
        }
    }
    // A kernel that declares reqd_work_group_size runs with that local size: OpenCL takes it for a NULL local_work_size,
    // and CUDA refuses any other block for the .reqntid NVVM turns it into, with an error that reaches the caller
    // without its cause (UR_RESULT_ERROR_UNKNOWN). So the required size comes before the choice made here, and a stated
    // local size other than it is refused when the launch is recorded, as clEnqueueNDRangeKernel refuses it with
    // CL_INVALID_WORK_GROUP_SIZE.
    const bool has_required_size = required_local_size[0] != 0;
    if (lws.empty()) {
        if (has_required_size) {
            std::copy(required_local_size.begin(), required_local_size.end(), block_extent);
        } else {
            default_local_size(global_extent, block_extent);
        }
    } else if (has_required_size && !std::equal(required_local_size.begin(), required_local_size.end(), block_extent)) {
        OPENVINO_THROW("[GPU] Kernel '",
                       kernel_name,
                       "' cannot be launched with the local size (",
                       block_extent[0],
                       ", ",
                       block_extent[1],
                       ", ",
                       block_extent[2],
                       "): it declares reqd_work_group_size(",
                       required_local_size[0],
                       ", ",
                       required_local_size[1],
                       ", ",
                       required_local_size[2],
                       ")");
    }
    // A grid has no partial blocks, so a local size that does not divide the global size would launch work-items past
    // it that the kernel cannot tell apart. OpenCL 2.0 allows such a last work-group to be smaller; that is not
    // implemented here, so the launch is refused instead.
    for (size_t d = 0; d < 3; ++d) {
        if (global_extent[d] % block_extent[d] != 0) {
            OPENVINO_THROW("[GPU] Kernel '",
                           kernel_name,
                           "' cannot be launched: its local size ",
                           block_extent[d],
                           " does not divide its global size ",
                           global_extent[d],
                           " in dimension ",
                           d,
                           ", and partial work-groups are not supported");
        }
        grid_extent[d] = global_extent[d] / block_extent[d];
    }

    // Dimension d of a work-group runs on block axis d, so the local size has to fit the CUDA block limits, which the
    // device reports through CL_DEVICE_MAX_WORK_ITEM_SIZES and CL_DEVICE_MAX_WORK_GROUP_SIZE: at most 1024 work-items,
    // and at most 64 along z. A local size beyond them is refused, as a local size that does not divide the global size
    // is; splitting a work-group across blocks would break barriers and __local sharing. The extents are checked one by
    // one first, so that the product cannot overflow.
    if (block_extent[0] > CUDA_MAX_BLOCK_THREADS || block_extent[1] > CUDA_MAX_BLOCK_THREADS || block_extent[2] > CUDA_MAX_BLOCK_THREADS ||
        block_extent[0] * block_extent[1] * block_extent[2] > CUDA_MAX_BLOCK_THREADS) {
        OPENVINO_THROW("[GPU] Kernel '",
                       kernel_name,
                       "' cannot be launched: its work-group (",
                       block_extent[0],
                       ", ",
                       block_extent[1],
                       ", ",
                       block_extent[2],
                       ") has more than ",
                       CUDA_MAX_BLOCK_THREADS,
                       " work-items, the most a CUDA block can hold");
    }
    if (block_extent[2] > CUDA_MAX_BLOCK_Z) {
        OPENVINO_THROW("[GPU] Kernel '",
                       kernel_name,
                       "' cannot be launched: its work-group (",
                       block_extent[0],
                       ", ",
                       block_extent[1],
                       ", ",
                       block_extent[2],
                       ") has more than ",
                       CUDA_MAX_BLOCK_Z,
                       " work-items in dimension 2, the most a CUDA block holds along z");
    }

    // CUDA caps grid.y and grid.z at 65535, and OpenCL has no query for that limit. A work-group count above it along
    // dimension 1 or 2 is moved to x, and rewrite_special_registers renames %ctaid/%nctaid to match. Work-groups are
    // independent, so their order does not matter and any exchange will do. Only x takes more than 65535, so a count
    // above it along two dimensions fits no exchange and is refused below; such a shape has 2^32 work-groups or more.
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
        OPENVINO_THROW("[GPU] Kernel '",
                       kernel_name,
                       "' cannot be launched: its work-group count (",
                       grid_extent[0],
                       ", ",
                       grid_extent[1],
                       ", ",
                       grid_extent[2],
                       ") does not fit a CUDA grid, ",
                       "which takes more than ",
                       CUDA_MAX_GRID_YZ,
                       " work-groups along one dimension only, and at most ",
                       CUDA_MAX_GRID_X,
                       " along that one");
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
// value. cuLaunchKernel copies as many bytes from a slot as the PTX declares the parameter to take, which launch()
// checks is the argument's own size, at most 8. The pointers point into `values`, so the struct is moved but never
// copied.
struct kernel_params {
    std::vector<uint64_t> values;
    std::vector<void*> pointers;

    kernel_params() = default;
    kernel_params(const kernel_params&) = delete;
    kernel_params& operator=(const kernel_params&) = delete;
    kernel_params(kernel_params&&) = default;
    kernel_params& operator=(kernel_params&&) = default;
};

// Builds the parameters of a launch for `args` (inside the native command, where the accessors' addresses are known).
// local_offsets[i] is the offset launch() chose for __local argument i in the dynamic shared memory.
kernel_params build_kernel_params(const std::vector<sycl_base_kernel::arg_t>& args,
                                  const std::vector<buffer_arg>& buffers,
                                  const std::vector<rw_accessor>& accessors,
                                  ::sycl::interop_handle& ih,
                                  const std::vector<uint64_t>& local_offsets) {
    using kind_t = sycl_base_kernel::arg_t::kind_t;
    kernel_params params;
    params.values.assign(args.size(), 0);
    params.pointers.resize(args.size());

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
        case kind_t::LOCAL_MEM:
            std::memcpy(slot, &local_offsets[i], sizeof(uint64_t));
            break;
        }
    }
    return params;
}

}  // anonymous namespace

void sycl_ptx_kernel::launch(::sycl::handler& cgh, const kernel_arguments_desc& args_desc) {
    // get_work_dim() reports 3 (see work_dim_register), so a kernel that calls it runs with three-dimensional NDRanges
    // only, rather than see a rank that is not its own.
    const size_t work_dim = args_desc.workGroups.global.size();
    if (_state->reads_work_dim && work_dim != 3) {
        OPENVINO_THROW("[GPU] Kernel '",
                       _state->kernel_name,
                       "' cannot be launched with a ",
                       work_dim,
                       "-dimensional NDRange: it calls get_work_dim(), which reports 3 on NVIDIA");
    }
    auto args = stored_args();
    // cuLaunchKernel reads one argument pointer per parameter of the entry point, so fewer arguments would make it read
    // past the array build_kernel_params() fills. As clEnqueueNDRangeKernel does for unset arguments and clSetKernelArg
    // for an index past the last parameter, refuse any other number of arguments.
    OPENVINO_ASSERT(args.size() == _state->param_count,
                    "[GPU] Kernel '",
                    _state->kernel_name,
                    "' has ",
                    _state->param_count,
                    " parameters in its PTX, but ",
                    args.size(),
                    " arguments were set");
    // cuLaunchKernel copies as many bytes for each argument as the PTX declares its parameter to take, from the 8-byte
    // slot build_kernel_params() fills for it. A by-value vector or struct parameter would make it read past the slots,
    // and a narrower parameter would take only part of an address or value. As clSetKernelArg does with
    // CL_INVALID_ARG_SIZE, refuse an argument whose size is not that of its parameter.
    for (size_t i = 0; i < args.size(); ++i) {
        size_t arg_size = sizeof(CUdeviceptr);
        const char* arg_kind = "buffer address";
        if (args[i].kind == arg_t::kind_t::SCALAR) {
            arg_size = scalar_size(args[i].scalar.t);
            arg_kind = "scalar";
        } else if (args[i].kind == arg_t::kind_t::LOCAL_MEM) {
            arg_size = sizeof(uint64_t);
            arg_kind = "__local buffer offset";
        }
        const uint32_t declared_size = _state->param_sizes[i];
        if (declared_size == 0) {
            OPENVINO_THROW("[GPU] Kernel '",
                           _state->kernel_name,
                           "' cannot be launched: the size of its parameter ",
                           i,
                           " cannot be read from its PTX, so a ",
                           arg_size,
                           "-byte ",
                           arg_kind,
                           " argument cannot be checked against it");
        }
        if (declared_size != arg_size) {
            OPENVINO_THROW("[GPU] Kernel '",
                           _state->kernel_name,
                           "' cannot be launched: its PTX declares parameter ",
                           i,
                           " as ",
                           declared_size,
                           " bytes, but its argument is a ",
                           arg_size,
                           "-byte ",
                           arg_kind);
        }
    }
    const cuda_dispatch dispatch =
        choose_cuda_dispatch(args_desc.workGroups.global, args_desc.workGroups.local, _state->required_local_size, _state->kernel_name);

    // The owning stream has already wired the dependency events onto this command group (handler) and will submit it
    // and create the resulting event. Here the buffer arguments get their accessors, the __local arguments their place
    // in the dynamic shared memory, and the dispatch is recorded.
    std::vector<rw_accessor> accessors;
    std::vector<buffer_arg> buffers(args.size());
    // __local arguments are offsets into the dynamic shared memory, to which the entry point adds the start of that
    // memory (add_dynamic_shared_base). Its start is aligned for every __local parameter, so each argument only has
    // to sit at a multiple of its own alignment.
    std::vector<uint64_t> local_offsets(args.size(), 0);
    uint64_t shared_mem_bytes = 0;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i].kind == arg_t::kind_t::LOCAL_MEM) {
            // The entry point relocates only the parameters the PTX marks as __local (add_dynamic_shared_base), so a
            // __local argument passed to any other parameter would be read as an address it is not.
            OPENVINO_ASSERT(i < _state->local_alignments.size() && _state->local_alignments[i] > 0,
                            "[GPU] Kernel '",
                            _state->kernel_name,
                            "' gets a __local buffer as argument ",
                            i,
                            ", but its PTX does not declare that parameter as one");
            // Both sums are checked before they are formed: a size near 2^64, as a negative size converted to size_t
            // gives, would wrap them, place this argument on top of an earlier one and leave a total small enough to
            // pass the device limit below. Without a wrap, a total beyond the device is refused there.
            const uint64_t align = _state->local_alignments[i];
            const uint64_t size = static_cast<uint64_t>(args[i].local_size);
            constexpr uint64_t max_bytes = std::numeric_limits<uint64_t>::max();
            if (shared_mem_bytes > max_bytes - (align - 1)) {
                OPENVINO_THROW("[GPU] Kernel '",
                               _state->kernel_name,
                               "' cannot be launched: its __local arguments need "
                               "more than 2^64 bytes of shared memory to align argument ",
                               i,
                               " to ",
                               align,
                               " bytes after ",
                               shared_mem_bytes,
                               " bytes");
            }
            local_offsets[i] = (shared_mem_bytes + align - 1) / align * align;
            if (size > max_bytes - local_offsets[i]) {
                OPENVINO_THROW("[GPU] Kernel '",
                               _state->kernel_name,
                               "' cannot be launched: its __local arguments need "
                               "more than 2^64 bytes of shared memory, with argument ",
                               i,
                               " of ",
                               size,
                               " bytes at offset ",
                               local_offsets[i]);
            }
            shared_mem_bytes = local_offsets[i] + size;
        }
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

    // The function is looked up here rather than in the native command, so that a module that fails to load, a block
    // the function cannot run or __local arguments the device cannot hold fail the submission with their message: an
    // exception thrown in the command only reaches the caller as UR_RESULT_ERROR_UNKNOWN, if at all. The command runs
    // on this thread right after the submission anyway, so nothing moves to a slower path. A command without
    // work-items launches nothing, so it needs no function.
    std::shared_ptr<cuda_function> function;
    if (!dispatch.empty()) {
        function = _state->function_for_launch(static_cast<size_t>(dispatch.layout), dispatch.block_threads());
        if (shared_mem_bytes > static_cast<uint64_t>(function->max_dynamic_shared_bytes)) {
            OPENVINO_THROW("[GPU] Kernel '",
                           _state->kernel_name,
                           "' cannot be launched with ",
                           dispatch.to_string(),
                           ": its __local arguments need ",
                           shared_mem_bytes,
                           " bytes of shared memory, more than the ",
                           function->max_dynamic_shared_bytes,
                           " bytes the device allows next to its ",
                           function->static_shared_bytes,
                           " bytes of static shared memory");
        }
    }

    // The command can run after the caller has released this kernel, so it holds the entry point state and the
    // function (which holds its module), not the kernel.
    cldnn::sycl::host_task(cgh,
                           [accessors = std::move(accessors),
                            buffers = std::move(buffers),
                            args = std::move(args),
                            local_offsets = std::move(local_offsets),
                            shared_mem_bytes = static_cast<unsigned int>(shared_mem_bytes),
                            state = _state,
                            function = std::move(function),
                            dispatch](::sycl::interop_handle ih) {
                               // As clEnqueueNDRangeKernel does since OpenCL 2.1, a command without work-items succeeds without launching
                               // anything: cuLaunchKernel would reject the zero grid. The task still runs, so the ordering it was given holds.
                               if (dispatch.empty()) {
                                   return;
                               }
                               kernel_params params = build_kernel_params(args, buffers, accessors, ih, local_offsets);
                               auto cu_stream = ih.get_native_queue<::sycl::backend::ext_oneapi_cuda>();
                               const auto launch_shape = [&]() {
                                   return dispatch.to_string() + ", " + std::to_string(shared_mem_bytes) + " bytes of shared memory";
                               };

                               CUresult res = cuLaunchKernel(function->cu_function,
                                                             dispatch.grid[0],
                                                             dispatch.grid[1],
                                                             dispatch.grid[2],
                                                             dispatch.block[0],
                                                             dispatch.block[1],
                                                             dispatch.block[2],
                                                             shared_mem_bytes,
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
