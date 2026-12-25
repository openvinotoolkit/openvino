// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <llvm/ADT/SmallVector.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/convert_common.hpp"
#include "gc/GpuCompiler.h"
#include "gc/Runtime/GpuRuntime.h"
#if GC_ENABLE_OCL
#    include "gc/Runtime/OclRuntime.h"
#    include "runtime/ocl/ocl_event.hpp"
#    include "runtime/ocl/ocl_memory.hpp"
#    include "runtime/ocl/ocl_stream.hpp"
#endif
#include "intel_gpu/primitives/mlir_primitive.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/kernel.hpp"
#include "intel_gpu/runtime/kernel_args.hpp"
#include "intel_gpu/runtime/kernel_builder.hpp"
#include "intel_gpu/runtime/layout.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "interface/gpu_runtime.hpp"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "primitive_inst.h"

namespace ov::intel_gpu::mlir {

namespace {

using ProgramArgs = std::vector<void*>;
using ProgramArgStorage = std::deque<::gc::gpu::ArgStorage>;
using ::gc::gpu::ArgType;

cldnn::scalar_desc::Types to_scalar_type(ArgType type) {
    switch (type) {
    case ArgType::I8:
        return cldnn::scalar_desc::Types::INT8;
    case ArgType::UI8:
        return cldnn::scalar_desc::Types::UINT8;
    case ArgType::I16:
        return cldnn::scalar_desc::Types::INT16;
    case ArgType::UI16:
        return cldnn::scalar_desc::Types::UINT16;
    case ArgType::I32:
        return cldnn::scalar_desc::Types::INT32;
    case ArgType::UI32:
        return cldnn::scalar_desc::Types::UINT32;
    case ArgType::I64:
        return cldnn::scalar_desc::Types::INT64;
    case ArgType::UI64:
        return cldnn::scalar_desc::Types::UINT64;
    case ArgType::F32:
        return cldnn::scalar_desc::Types::FLOAT32;
    case ArgType::F64:
        return cldnn::scalar_desc::Types::FLOAT64;
    case ArgType::PTR:
        break;
    }
    OPENVINO_THROW("[GPU] Unexpected scalar ArgType for an MLIR kernel");
}

// Created by the compiled program and destroyed by it, thus outliving the runtime.
// Holds no per-stream state: the kernels and their argument descriptors are cached
// by the stream-local runtime, see GcGpuRuntime::kernel_data().
struct GcKernel {
    GcKernel(const uint8_t* bin, size_t size, std::string name, uint32_t n_args, const ArgType* arg_types)
        : bin(bin),
          size(size),
          name(std::move(name)),
          argTypes(arg_types, arg_types + n_args) {}

    const uint8_t* const bin;
    const size_t size;
    const std::string name;
    const std::vector<ArgType> argTypes;
};

// The handles passed to the generated code are typed: Event* and Memory* are the
// addresses of the slots, owned by GcGpuRuntime::events and GcGpuRuntime::memories.
class GcGpuRuntime final : public ::gc::gpu::GpuRuntime<GcKernel, cldnn::event::ptr, cldnn::memory::ptr>, public MLIRGpuRuntime {
public:
    GcGpuRuntime(cldnn::stream& stream, cldnn::engine& engine) : gpuStream(stream), gpuEngine(engine) {
        const auto& info = engine.get_device_info();
        deviceInfo = ::gc::gpu::DeviceInfo{info.device_id};
        deviceInfo.name = info.dev_name;
        deviceInfo.maxWgSize = static_cast<uint32_t>(info.max_work_group_size);
    }

    [[nodiscard]] cldnn::stream& stream() const {
        return gpuStream;
    }

    [[nodiscard]] const ::gc::gpu::DeviceInfo& getDeviceInfo() const override {
        return deviceInfo;
    }

    Kernel* createKernel(const uint8_t* data, size_t size, const char* name, uint32_t n_args, ArgType* arg_types) override {
        return guard([&] {
            return new GcKernel(data, size, name, n_args, arg_types);
        });
    }

    // Called by the GC-generated code via gcGpuDestroyKernelName, the program owns the kernels.
    static void destroyKernel(Kernel* kernel) {
        delete kernel;
    }

    Event* launch(Kernel* kernel,
                  void** args,
                  uint32_t n_args,
                  uint32_t grid_x,
                  uint32_t grid_y,
                  uint32_t grid_z,
                  uint32_t block_x,
                  uint32_t block_y,
                  uint32_t block_z,
                  Event* const* deps,
                  uint32_t n_deps) override {
        return guard([&] {
            OPENVINO_DEBUG_ASSERT(grid_x && grid_y && grid_z && block_x && block_y && block_z, "[GPU] MLIR kernel launch with a zero grid or local size");

            const auto& gc_kernel = *kernel;
            auto& kd = kernel_data(gc_kernel, n_args);

            auto& global = kd.desc.workGroups.global;
            auto& local = kd.desc.workGroups.local;
            global[0] = static_cast<size_t>(grid_x) * block_x;
            global[1] = static_cast<size_t>(grid_y) * block_y;
            global[2] = static_cast<size_t>(grid_z) * block_z;
            local[0] = block_x;
            local[1] = block_y;
            local[2] = block_z;

            set_arg_values(kd, gc_kernel.argTypes, args);
            gpuStream.set_arguments(*kd.kernel, kd.desc, kd.args);
            auto* ev = store_event(gpuStream.enqueue_kernel(*kd.kernel, kd.desc, kd.args, collect_events(deps, n_deps), /*is_output_event=*/true));
            eventScratch.clear();
            kd.args.intermediates.clear();
            return ev;
        });
    }

    Memory* allocDevice(size_t size, size_t alignment) override {
        return alloc(size, alignment, cldnn::allocation_type::usm_device);
    }
    Memory* allocShared(size_t size, size_t alignment) override {
        return alloc(size, alignment, cldnn::allocation_type::usm_shared);
    }
    Memory* allocHost(size_t size, size_t alignment) override {
        return alloc(size, alignment, cldnn::allocation_type::usm_host);
    }

    void free(Memory* ptr) override {
        // After a failure wait() is a no-op, kernels may still use the buffer: keep it until finish().
        if (!error) {
            ptr->reset();
        }
    }

    Event* memcpy(const Memory* src, Memory* dst, size_t size, Event* const* deps, uint32_t n_deps) override {
        return guard([&] {
            enqueue_copy_barrier(deps, n_deps);
            return store_event((*dst)->copy_from(gpuStream, **src, 0, 0, size, /*blocking=*/false));
        });
    }

    Event* memcpyFromHost(const void* src, Memory* dst, size_t size, Event* const* deps, uint32_t n_deps) override {
        return guard([&] {
            enqueue_copy_barrier(deps, n_deps);
            return store_event((*dst)->copy_from(gpuStream, src, 0, 0, size, /*blocking=*/false));
        });
    }

    void wait(Event* const* events, uint32_t n_events) override {
        guard([&] {
            gpuStream.wait_for_events(collect_events(events, n_events));
            std::for_each_n(events, n_events, [](Event* ev) {
                ev->reset();
            });
            eventScratch.clear();
        });
    }

    Memory* store_memory(cldnn::memory::ptr mem) {
        memories.push_back(std::move(mem));
        return &memories.back();
    }

    Event* store_event(cldnn::event::ptr event) {
        events.push_back(std::move(event));
        return &events.back();
    }

    // Copies the events into the scratch vector, reused to keep the capacity.
    const std::vector<cldnn::event::ptr>& collect_events(Event* const* events, uint32_t n) {
        eventScratch.clear();
        for (uint32_t i = 0; i < n; ++i) {
            if (const auto& ev = *events[i]) {
                eventScratch.push_back(ev);
            }
        }
        return eventScratch;
    }

    static void register_self() {
        MLIRGpuRuntime::create = &create_runtime;
    }

private:
    void enqueue_copy_barrier(Event* const* deps, uint32_t n_deps) {
        if (const auto& evs = collect_events(deps, n_deps); !evs.empty()) {
            gpuStream.enqueue_barrier(evs);
        }
        eventScratch.clear();
    }

    struct KernelData {
        cldnn::kernel::ptr kernel;
        // The argument and scalar descriptors are built once, only the values change per launch.
        cldnn::kernel_arguments_desc desc;
        cldnn::kernel_arguments_data args;
    };

    // The kernels are stream-local, while GcKernel is shared by all the streams running the program.
    // The program, and thus the GcKernel keys, outlive this runtime.
    KernelData& kernel_data(const GcKernel& kernel, uint32_t n_args) {
        OPENVINO_DEBUG_ASSERT(kernel.argTypes.size() == n_args,
                              "[GPU] An MLIR kernel is launched with ",
                              n_args,
                              " arguments, while ",
                              kernel.argTypes.size(),
                              " are declared");

        if (auto it = kernels.find(&kernel); it != kernels.end()) {
            return it->second;
        }

        KernelData kd;
        std::vector<cldnn::kernel::ptr> built;
        constexpr uint8_t spirv_magic[] = {0x03, 0x02, 0x23, 0x07};
        const bool is_spirv = kernel.size >= sizeof(spirv_magic) && std::memcmp(kernel.bin, spirv_magic, sizeof(spirv_magic)) == 0;
        const auto format = is_spirv ? cldnn::KernelFormat::SPIRV : cldnn::KernelFormat::NATIVE_BIN;
        gpuEngine.create_kernel_builder()->build_kernels(kernel.bin, kernel.size, format, "", built);
        auto found = std::find_if(built.begin(), built.end(), [&kernel](const cldnn::kernel::ptr& k) {
            return k->get_id() == kernel.name;
        });
        OPENVINO_ASSERT(found != built.end(), "[GPU] Kernel '", kernel.name, "' is not found in the compiled MLIR module");
        kd.kernel = std::move(*found);

        uint32_t mem_idx = 0;
        kd.desc.arguments.reserve(n_args);
        for (auto type : kernel.argTypes) {
            if (type == ArgType::PTR) {
                kd.desc.arguments.push_back({cldnn::argument_desc::Types::INTERNAL_BUFFER, mem_idx++});
            } else {
                kd.desc.arguments.push_back({cldnn::argument_desc::Types::SCALAR, static_cast<uint32_t>(kd.desc.scalars.size())});
                kd.desc.scalars.push_back({to_scalar_type(type), {}});
            }
        }
        kd.args.intermediates.reserve(mem_idx);
        auto& cached = kernels.emplace(&kernel, std::move(kd)).first->second;
        cached.args.scalars = &cached.desc.scalars;
        return cached;
    }

    static void set_arg_values(KernelData& kd, const std::vector<ArgType>& types, void** args) {
        kd.args.intermediates.clear();
        size_t scalar_idx = 0;
        for (size_t i = 0; i < types.size(); ++i) {
            if (types[i] == ArgType::PTR) {
                // A pointer argument is a Memory*, returned by alloc*() or passed via storeMemref().
                auto* held = *static_cast<Memory**>(args[i]);
                OPENVINO_ASSERT(held && *held, "[GPU] MLIR kernel pointer argument ", i, " is null");
                kd.args.intermediates.push_back(*held);
            } else {
                std::memcpy(&kd.desc.scalars[scalar_idx++].v, args[i], ::gc::gpu::argSize(types[i]));
            }
        }
    }

    Memory* alloc(size_t size, size_t alignment, cldnn::allocation_type type) {
        return guard([&] {
            cldnn::layout layout({static_cast<int64_t>(std::max<size_t>(size, 1))}, ov::element::u8, cldnn::format::bfyx);
            auto mem = gpuEngine.allocate_memory(layout, type, /*reset=*/false);
            void* ptr = mem->buffer_ptr();
            OPENVINO_ASSERT(ptr != nullptr, "[GPU] Failed to allocate ", size, " bytes of USM memory");
            // USM allocator chooses alignment; only verify the GC request.
            OPENVINO_ASSERT(alignment == 0 || reinterpret_cast<uintptr_t>(ptr) % alignment == 0,
                            "[GPU] USM allocation is not aligned to ",
                            alignment,
                            " bytes as requested by an MLIR program");
            return store_memory(std::move(mem));
        });
    }

    // Runs the given function and captures any exception, turning subsequent calls into no-ops.
    template <typename F>
    auto guard(F&& fn) noexcept -> decltype(fn()) {
        using R = decltype(fn());
        if (!error) {
            try {
                return fn();
            } catch (...) {
                error = std::current_exception();
            }
        }
        if constexpr (std::is_same_v<R, Event*>) {
            return &noEvent;
        } else if constexpr (std::is_same_v<R, Memory*>) {
            return &noMemory;
        } else if constexpr (!std::is_void_v<R>) {
            return R{};
        }
    }

    void reset() noexcept {
        events.clear();
        memories.clear();
        eventScratch.clear();
        eventHandles.clear();
        error = nullptr;
    }

    friend class GcGpuProgram;
    cldnn::stream& gpuStream;
    cldnn::engine& gpuEngine;
    ::gc::gpu::DeviceInfo deviceInfo;
    std::unordered_map<const GcKernel*, KernelData> kernels;
    std::deque<cldnn::memory::ptr> memories;
    std::deque<cldnn::event::ptr> events;
    std::vector<cldnn::event::ptr> eventScratch;
    std::vector<Event*> eventHandles;
    ProgramArgs args;
    ProgramArgStorage arg_storage;
    std::exception_ptr error;
    // Null slots returned by the callbacks after a failure.
    Event noEvent;
    Memory noMemory;

    static std::unique_ptr<MLIRGpuRuntime> create_runtime(cldnn::stream& stream, cldnn::engine& engine) {
        return std::make_unique<GcGpuRuntime>(stream, engine);
    }
};

class GcGpuProgram final : public MLIRGpuProgram {
public:
    GcGpuProgram(::gc::gpu::GpuCompiler& compiler, ::mlir::OwningOpRef<::mlir::ModuleOp> module, uint32_t device_id, InputOrders input_orders)
        : MLIRGpuProgram(std::move(input_orders)) {
        const bool dump = is_debug();
        if (dump) {
            OPENVINO_MLIR_DEBUG_PRINT("-------------- Source MLIR --------------");
            module->print(llvm::errs());
            OPENVINO_MLIR_DEBUG_PRINT("-----------------------------------------");
        }

        ::gc::gpu::GpuCompiler::Options opts(device_id);
        opts.wait = false;
        opts.dump = dump;
        future = compiler.compile<GcGpuRuntime>(std::move(module), opts);
    }

    void wait_compiled() override {
        if (program) {
            return;
        }
        program = future.get();
        OPENVINO_ASSERT(program != nullptr, "[GPU] Failed to compile an MLIR subgraph with the Graph Compiler");
        future = {};
    }

    cldnn::event::ptr execute(MLIRGpuRuntime& runtime,
                              const ov::Node& op,
                              cldnn::primitive_inst& instance,
                              const std::vector<cldnn::event::ptr>& deps,
                              bool need_event) override {
        OPENVINO_ASSERT(program != nullptr, "[GPU] MLIR program is not compiled");
        OPENVINO_ASSERT(op.get_input_size() == instance.inputs_memory_count(), "[GPU] mlir_primitive '", instance.id(), "': input count mismatch");
        OPENVINO_ASSERT(op.get_output_size() == instance.outputs_memory_count(), "[GPU] mlir_primitive '", instance.id(), "': output count mismatch");
        // GcGpuRuntime is the only MLIRGpuRuntime, see create_runtime().
        auto& rt = static_cast<GcGpuRuntime&>(runtime);
        const struct Cleanup {
            GcGpuRuntime& rt;
            ~Cleanup() {
                rt.reset();
            }
        } cleanup{rt};

        ::gc::gpu::ArgsBuilder<ProgramArgs, ProgramArgStorage> builder(rt.args, rt.arg_storage);
        const auto store_memref = [&](const cldnn::memory::ptr& mem, size_t idx, bool input, unsigned rank, ov::element::Type type) {
            const auto argument = [&]() -> std::string {
                if (!input) {
                    return "output " + std::to_string(idx);
                }
                const auto& dependency = instance.dependencies().at(idx);
                return "input " + std::to_string(idx) + " from dependency '" + dependency.first->id() + "' (" +
                       dependency.first->get_node().get_primitive()->type_string() + ")";
            };

            const auto& layout = mem->get_layout();
            // Input formats are validated against the program's requirements in mlir_primitive_impl::execute_impl;
            // Here we only validate that the format can be expressed as memref strides (is supported by gc-runtime).
            OPENVINO_ASSERT(cldnn::mlir_primitive::is_strided_format(layout.format),
                            "[GPU] mlir_primitive '",
                            instance.id(),
                            "', ",
                            argument(),
                            ": blocked formats are not supported, got ",
                            layout.format.to_string());
            OPENVINO_ASSERT(!layout.data_padding, "[GPU] mlir_primitive '", instance.id(), "', ", argument(), ": padded buffers are not supported");
            OPENVINO_ASSERT(mem->buffer_ptr() != nullptr, "[GPU] mlir_primitive '", instance.id(), "' requires USM buffers");
            OPENVINO_ASSERT(layout.data_type == type,
                            "[GPU] mlir_primitive '",
                            instance.id(),
                            "', ",
                            argument(),
                            ": element type mismatch, layout ",
                            layout.data_type,
                            " vs ",
                            type);
            auto* held = rt.store_memory(mem);

            const auto& ps = layout.get_partial_shape();
            OPENVINO_ASSERT(ps.size() >= rank, "[GPU] mlir_primitive '", instance.id(), "': expected rank ", rank, ", got ", ps.size());
            for (size_t i = ps.size(); i--;) {
                OPENVINO_ASSERT(ps[i].is_static(), "[GPU] mlir_primitive '", instance.id(), "' requires static buffer dimensions");
                OPENVINO_ASSERT(i < rank || ps[i].get_length() == 1,
                                "[GPU] mlir_primitive '",
                                instance.id(),
                                "': trailing dimension ",
                                i,
                                " of ",
                                argument(),
                                " is not 1");
            }
            // Element strides in logical order, derived from the format.
            const auto pitches = layout.get_pitches();
            OPENVINO_ASSERT(pitches.size() >= rank, "[GPU] mlir_primitive '", instance.id(), "', ", argument(), ": unexpected pitches rank ", pitches.size());

            builder.storeMemref(
                held,
                rank,
                [&](unsigned i) {
                    return ps[i].get_length();
                },
                [&](unsigned i) {
                    return static_cast<int64_t>(pitches[i]);
                });
        };

        llvm::SmallVector<unsigned, 16> ranks;
        ranks.reserve(op.get_input_size() + op.get_output_size());
        const auto store_all = [&](size_t n, bool input) {
            for (size_t i = 0; i < n; ++i) {
                const auto rank = input ? op.get_input_partial_shape(i).rank() : op.get_output_partial_shape(i).rank();
                OPENVINO_ASSERT(rank.is_static(), "[GPU] MLIR subgraph arguments must have a static rank");
                const auto r = static_cast<unsigned>(rank.get_length());
                store_memref(input ? instance.input_memory_ptr(i) : instance.output_memory_ptr(i),
                             i,
                             input,
                             r,
                             input ? op.get_input_element_type(i) : op.get_output_element_type(i));
                ranks.push_back(r);
            }
        };
        store_all(op.get_input_size(), /*input=*/true);
        store_all(op.get_output_size(), /*input=*/false);

        for (const auto& dep : deps) {
            rt.eventHandles.push_back(rt.store_event(dep));
        }

        auto** events = program->main(builder.build(*program),
                                      &rt,
                                      rt.eventHandles.empty() ? nullptr : rt.eventHandles.data(),
                                      static_cast<uint32_t>(rt.eventHandles.size()));
        if (rt.error) {
            try {
                rt.stream().finish();
            } catch (...) {
            }
            std::rethrow_exception(rt.error);
        }
        // Copy the completions out; do not wait(). OV owns the events after this.
        // main() waits for the buffers it has allocated and frees them, so dropping the frame is safe.
        const auto& completions = rt.collect_events(events, program->eventNum());
        return completions.empty() ? rt.stream().enqueue_marker(deps, need_event) : rt.stream().aggregate_events(completions, /*group=*/true, need_event);
    }

private:
    ::gc::gpu::FutureProgram future;
    std::shared_ptr<::gc::gpu::Program> program;
};

#if !GC_ENABLE_IGC && GC_ENABLE_OCL
class GcOclRuntime final : public MLIRGpuRuntime {
public:
    GcOclRuntime(cldnn::stream& stream, cldnn::engine&) : gpuStream(stream), oclRuntime(::gc::gpu::OclRuntime::create(get_queue(stream))) {}

    cldnn::stream& stream() const {
        return gpuStream;
    }

    ::gc::gpu::OclRuntime& runtime() const {
        return *oclRuntime;
    }

    static void register_self() {
        MLIRGpuRuntime::create = &create_runtime;
    }

private:
    static cl_command_queue get_queue(cldnn::stream& stream) {
        auto* ocl_stream = dynamic_cast<cldnn::ocl::ocl_stream*>(&stream);
        OPENVINO_ASSERT(ocl_stream, "[GPU] The portable Graph Compiler backend requires an OpenCL queue");
        return ocl_stream->get_cl_queue().get();
    }

    static std::unique_ptr<MLIRGpuRuntime> create_runtime(cldnn::stream& stream, cldnn::engine& engine) {
        return std::make_unique<GcOclRuntime>(stream, engine);
    }

    cldnn::stream& gpuStream;
    std::shared_ptr<::gc::gpu::OclRuntime> oclRuntime;
};

class GcOclProgram final : public MLIRGpuProgram {
public:
    GcOclProgram(::gc::gpu::GpuCompiler& compiler, ::mlir::OwningOpRef<::mlir::ModuleOp> module, uint32_t device_id, InputOrders input_orders)
        : MLIRGpuProgram(std::move(input_orders)) {
        const bool dump = is_debug();
        if (dump) {
            OPENVINO_MLIR_DEBUG_PRINT("-------------- Source MLIR --------------");
            module->print(llvm::errs());
            OPENVINO_MLIR_DEBUG_PRINT("-----------------------------------------");
        }

        ::gc::gpu::GpuCompiler::Options opts(device_id);
        opts.wait = false;
        opts.dump = dump;
        opts.backend = ::gc::gpu::GpuBackend::OpenCL;
        future = compiler.compile<::gc::gpu::OclRuntime>(std::move(module), opts);
    }

    void wait_compiled() override {
        if (program) {
            return;
        }
        program = future.get();
        OPENVINO_ASSERT(program != nullptr, "[GPU] Failed to compile an MLIR subgraph with the Graph Compiler");
        future = {};
    }

    cldnn::event::ptr execute(MLIRGpuRuntime& runtime,
                              const ov::Node& op,
                              cldnn::primitive_inst& instance,
                              const std::vector<cldnn::event::ptr>& deps,
                              bool need_event) override {
        OPENVINO_ASSERT(program != nullptr, "[GPU] MLIR program is not compiled");
        OPENVINO_ASSERT(op.get_input_size() == instance.inputs_memory_count(), "[GPU] mlir_primitive '", instance.id(), "': input count mismatch");
        OPENVINO_ASSERT(op.get_output_size() == instance.outputs_memory_count(), "[GPU] mlir_primitive '", instance.id(), "': output count mismatch");
        auto& rt = static_cast<GcOclRuntime&>(runtime);
        std::deque<::gc::gpu::OclMemory> buffers;
        ::gc::gpu::SmallBuilder<> builder;

        const auto store_memref = [&](const cldnn::memory::ptr& mem, size_t idx, bool input, unsigned rank, ov::element::Type type) {
            const auto argument = [&]() -> std::string {
                if (!input) {
                    return "output " + std::to_string(idx);
                }
                const auto& dependency = instance.dependencies().at(idx);
                return "input " + std::to_string(idx) + " from dependency '" + dependency.first->id() + "' (" +
                       dependency.first->get_node().get_primitive()->type_string() + ")";
            };

            const auto& layout = mem->get_layout();
            OPENVINO_ASSERT(cldnn::format::is_default_format(layout.format), "[GPU] Only plain layouts are supported by mlir_primitive '", instance.id(), "'");
            OPENVINO_ASSERT(!layout.data_padding, "[GPU] mlir_primitive '", instance.id(), "', ", argument(), ": padded buffers are not supported");
            auto* ocl_mem = dynamic_cast<cldnn::ocl::gpu_buffer*>(mem.get());
            auto handle = ocl_mem ? ocl_mem->get_buffer().get() : nullptr;
            OPENVINO_ASSERT(handle, "[GPU] mlir_primitive '", instance.id(), "' requires OpenCL buffers for the portable Graph Compiler backend");
            OPENVINO_ASSERT(layout.data_type == type,
                            "[GPU] mlir_primitive '",
                            instance.id(),
                            "', ",
                            argument(),
                            ": element type mismatch, layout ",
                            layout.data_type,
                            " vs ",
                            type);
            auto* held = &buffers.emplace_back(handle);

            const auto& ps = layout.get_partial_shape();
            OPENVINO_ASSERT(ps.size() >= rank, "[GPU] mlir_primitive '", instance.id(), "': expected rank ", rank, ", got ", ps.size());
            llvm::SmallVector<int64_t, 12> strides(ps.size());
            int64_t stride = 1;
            for (size_t i = ps.size(); i--;) {
                OPENVINO_ASSERT(ps[i].is_static(), "[GPU] mlir_primitive '", instance.id(), "' requires static buffer dimensions");
                OPENVINO_ASSERT(i < rank || ps[i].get_length() == 1,
                                "[GPU] mlir_primitive '",
                                instance.id(),
                                "': trailing dimension ",
                                i,
                                " of ",
                                argument(),
                                " is not 1");
                strides[i] = stride;
                stride *= ps[i].get_length();
            }

            builder.storeMemref(
                held,
                rank,
                [&](unsigned i) {
                    return ps[i].get_length();
                },
                [&](unsigned i) {
                    return strides[i];
                });
        };

        const auto store_all = [&](size_t n, bool input) {
            for (size_t i = 0; i < n; ++i) {
                const auto rank = input ? op.get_input_partial_shape(i).rank() : op.get_output_partial_shape(i).rank();
                OPENVINO_ASSERT(rank.is_static(), "[GPU] MLIR subgraph arguments must have a static rank");
                store_memref(input ? instance.input_memory_ptr(i) : instance.output_memory_ptr(i),
                             i,
                             input,
                             static_cast<unsigned>(rank.get_length()),
                             input ? op.get_input_element_type(i) : op.get_output_element_type(i));
            }
        };
        store_all(op.get_input_size(), /*input=*/true);
        store_all(op.get_output_size(), /*input=*/false);

        if (!deps.empty()) {
            rt.stream().enqueue_barrier(deps);
        }
        auto** events = program->main(builder.build(*program), &rt.runtime());
        std::vector<cldnn::event::ptr> completions;
        completions.reserve(program->eventNum());
        for (uint32_t i = 0; i < program->eventNum(); ++i) {
            if (events[i]) {
                completions.push_back(std::make_shared<cldnn::ocl::ocl_event>(cl::Event(events[i])));
            }
        }
        return completions.empty() ? rt.stream().enqueue_marker({}, need_event) : rt.stream().aggregate_events(completions, /*group=*/true, need_event);
    }

private:
    ::gc::gpu::FutureProgram future;
    std::shared_ptr<::gc::gpu::Program> program;
};
#endif

}  // namespace

void register_mlir_gpu_runtime() {
#if !GC_ENABLE_IGC && GC_ENABLE_OCL
    GcOclRuntime::register_self();
#else
    GcGpuRuntime::register_self();
#endif
}

std::shared_ptr<MLIRGpuProgram> create_gpu_program(::mlir::OwningOpRef<::mlir::ModuleOp> module, uint32_t device_id, InputOrders input_orders) {
#if !GC_ENABLE_IGC && GC_ENABLE_OCL
    return std::make_shared<GcOclProgram>(::gc::gpu::GpuCompiler::get(), std::move(module), device_id, std::move(input_orders));
#else
    return std::make_shared<GcGpuProgram>(::gc::gpu::GpuCompiler::get(), std::move(module), device_id, std::move(input_orders));
#endif
}

}  // namespace ov::intel_gpu::mlir
