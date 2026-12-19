// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#pragma once

#include <array>
#include <cstdint>
#include <exception>
#include <memory>
#include <sycl/sycl.hpp>
#include <vector>

#include "cudnn_context.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/memory_caps.hpp"
#include "primitive_inst.h"
#include "sycl/sycl_base_event.hpp"
#include "sycl/sycl_memory.hpp"
#include "sycl/sycl_stream.hpp"

// The cuDNN backends only exist for the NVIDIA DPC++ target, where the native command extension is
// available. Keeping a second submission path (host_task with host-side synchronization) would double
// the synchronization rules, so a build without the extension is rejected instead.
#if !defined(SYCL_EXT_ONEAPI_ENQUEUE_NATIVE_COMMAND)
#    error "The cuDNN GPU backend requires the SYCL native command extension (ext_codeplay_enqueue_native_command)"
#endif

namespace cldnn {
namespace cudnn {

/// @brief Base of the cuDNN implementations: submission through a native command, shared state lookup.
template <class PType>
struct typed_primitive_cudnn_impl : public typed_primitive_impl<PType> {
    typed_primitive_cudnn_impl(const engine& engine, const ExecutionConfig& config, std::shared_ptr<WeightsReorderParams> weights_reorder = nullptr)
        : typed_primitive_impl<PType>(weights_reorder, "cudnn_kernel"),
          _engine(&engine),
          _config(config) {}

    typed_primitive_cudnn_impl() : typed_primitive_impl<PType>({}, "undef") {}

    bool is_cpu() const override {
        return false;
    }

    bool is_onednn() const override {
        return false;
    }

    // The submitted body carries values that the host computed for this step (metadata, page tables,
    // bucket sizes), so replaying the recorded calls of an earlier step would run with stale values.
    bool supports_replay() const override {
        return false;
    }

    // The cuDNN implementations do not read their inputs on the host outside the prepare stage, so their
    // producers do not have to allocate lockable memory.
    bool requires_lockable_input() const override {
        return false;
    }

    bool requires_update(primitive_inst&, const kernel_impl_params&) const override {
        return false;
    }

protected:
    // Native memory arguments of one command: paged attention passes the K/V caches, the new K/V, the
    // query and the output.
    static constexpr size_t kMaxNativeMems = 6;

    void init_kernels(const kernels_cache&, const kernel_impl_params&) override {}

    void set_arguments_impl(typed_primitive_inst<PType>& instance) override {
        if (!instance.is_dynamic()) {
            instance.update_shape_info_tensor(*instance.get_impl_params());
        }
    }

    void set_arguments_impl(typed_primitive_inst<PType>&, kernel_arguments_data&) override {}

    static std::vector<::sycl::event> to_sycl_events(const std::vector<event::ptr>& deps) {
        std::vector<::sycl::event> events;
        events.reserve(deps.size());
        for (const auto& dep : deps) {
            if (auto sycl_base_ev = std::dynamic_pointer_cast<sycl::sycl_base_event>(dep)) {
                events.push_back(sycl_base_ev->get());
            }
        }
        return events;
    }

    // The registry keeps the contexts weakly, so an implementation has to hold the strong reference for as
    // long as it uses the context. An implementation restored from a model cache starts without one.
    cudnn_context& context(const engine& eng) const {
        if (!m_ctx) {
            m_ctx = cudnn_context::get(eng);
        }
        return *m_ctx;
    }

    /// @brief Device memory passed to a native command.
    ///
    /// USM memory is resolved on the host, because a USM pointer is device accessible as is. A SYCL
    /// buffer needs an accessor that outlives the command, so its pointer is resolved in the callable
    /// through the interop handle; write marks a buffer the command writes.
    struct native_mem {
        memory::ptr mem;
        bool write = false;
    };

    /// @brief Enqueues body as a native CUDA command on the SYCL queue.
    ///
    /// The body receives the CUDA stream and the device pointers of mems in the same order. It must only
    /// enqueue stream-ordered work: the callable may run before the dependencies complete, and only the
    /// work it adds to the native stream inherits the depends_on and accessor dependencies. A failure of
    /// the body is an asynchronous error of the queue: the next synchronization (stream.finish()) rethrows
    /// it in the request that submitted the work.
    template <typename Body>
    event::ptr submit_native(sycl::sycl_stream& stream, const std::vector<::sycl::event>& deps, const std::vector<native_mem>& mems, Body&& body) {
        OPENVINO_ASSERT(mems.size() <= kMaxNativeMems,
                        "[GPU] At most ",
                        kMaxNativeMems,
                        " memory arguments are supported by the cuDNN submit helper, got ",
                        mems.size());

        std::array<void*, kMaxNativeMems> usm_ptrs{};
        std::array<bool, kMaxNativeMems> needs_accessor{};
        for (size_t i = 0; i < mems.size(); ++i) {
            if (!mems[i].mem) {
                continue;
            }
            const auto alloc_type = mems[i].mem->get_allocation_type();
            if (memory_capabilities::is_usm_type(alloc_type)) {
                usm_ptrs[i] = mems[i].mem->buffer_ptr();
            } else {
                OPENVINO_ASSERT(alloc_type == allocation_type::sycl_buffer, "[GPU] Unsupported allocation type for the cuDNN backend: ", alloc_type);
                // A written buffer needs a read_write accessor, a read-only one a read accessor (chosen below).
                needs_accessor[i] = true;
            }
        }

        auto cudnn_ctx = m_ctx;
        OPENVINO_ASSERT(cudnn_ctx != nullptr, "[GPU] cuDNN context is not initialized");

        ::sycl::event ev = stream.get_sycl_queue().submit([&](::sycl::handler& cgh) {
            cgh.depends_on(deps);

            using read_accessor = ::sycl::accessor<std::byte, 1, ::sycl::access::mode::read>;
            using write_accessor = ::sycl::accessor<std::byte, 1, ::sycl::access::mode::read_write>;
            std::array<read_accessor, kMaxNativeMems> read_accessors;
            std::array<write_accessor, kMaxNativeMems> write_accessors;
            for (size_t i = 0; i < mems.size(); ++i) {
                if (!needs_accessor[i]) {
                    continue;
                }
                // The buffer type is dependent inside this class template, so get_access needs the
                // template disambiguator; without it clang parses '<' as a comparison.
                auto buffer_mem = std::dynamic_pointer_cast<sycl::gpu_buffer>(mems[i].mem);
                if (mems[i].write) {
                    write_accessors[i] = buffer_mem->get_buffer().template get_access<::sycl::access::mode::read_write>(cgh);
                } else {
                    read_accessors[i] = buffer_mem->get_buffer().template get_access<::sycl::access::mode::read>(cgh);
                }
            }

            cgh.ext_codeplay_enqueue_native_command([=](::sycl::interop_handle ih) {
                try {
                    CUcontext cu_ctx = ih.get_native_context<::sycl::backend::ext_oneapi_cuda>();
                    cudnn_ctx->check_native_context(cu_ctx);
                    cu_context_guard guard(cu_ctx);
                    cudaStream_t native_stream = ih.get_native_queue<::sycl::backend::ext_oneapi_cuda>();

                    std::array<void*, kMaxNativeMems> ptrs{};
                    for (size_t i = 0; i < mems.size(); ++i) {
                        if (!needs_accessor[i]) {
                            ptrs[i] = usm_ptrs[i];
                        } else if (mems[i].write) {
                            auto native = ih.get_native_mem<::sycl::backend::ext_oneapi_cuda>(write_accessors[i]);
                            ptrs[i] = reinterpret_cast<void*>(static_cast<uintptr_t>(native));
                        } else {
                            auto native = ih.get_native_mem<::sycl::backend::ext_oneapi_cuda>(read_accessors[i]);
                            ptrs[i] = reinterpret_cast<void*>(static_cast<uintptr_t>(native));
                        }
                    }

                    body(native_stream, ptrs);
                } catch (const std::exception& e) {
                    // Let the runtime report the failure as an asynchronous error of this submission,
                    // which the request's next stream synchronization rethrows. The runtime replaces the
                    // message with a generic enqueue failure, so keep the original one in the debug log.
                    GPU_DEBUG_LOG << "[cudnn] native command failed: " << e.what() << std::endl;
                    throw;
                } catch (...) {
                    GPU_DEBUG_LOG << "[cudnn] native command failed with an unknown exception" << std::endl;
                    throw;
                }
            });
        });

        return stream.create_base_event(ev);
    }

    const engine* _engine = nullptr;
    ExecutionConfig _config;
    mutable std::shared_ptr<cudnn_context> m_ctx;
};

}  // namespace cudnn
}  // namespace cldnn
