// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/vm/npu_vm_runtime_api.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "openvino/core/except.hpp"
#include "openvino/util/file_util.hpp"
#include "openvino/util/shared_object.hpp"

namespace intel_npu {

namespace {
constexpr std::string_view VM_RUNTIME_NAME = "openvino_intel_npu_vm_runtime";

std::string g_libName{VM_RUNTIME_NAME};
bool g_instanceCreated{false};

class LoadedExecutionContext final : public vm::IExecutionContext {
public:
    LoadedExecutionContext(std::shared_ptr<vm::IExecutionContext> impl, std::shared_ptr<void> lib)
        : _lib(std::move(lib)),
          _impl(std::move(impl)) {}

    ~LoadedExecutionContext() override {
        _impl.reset();
    }

    void predictOutputShape(vm::Span<vm::MemRef> inputs, vm::Span<vm::MemRef> outputs) override {
        _impl->predictOutputShape(inputs, outputs);
    }

    void execute(vm::Span<vm::MemRef> inputs,
                 vm::Span<vm::MemRef> outputs,
                 ze_command_queue_handle_t commandQueue,
                 const vm::QueueConfigUpdate& queueConfig) override {
        _impl->execute(inputs, outputs, commandQueue, queueConfig);
    }

    void hostSync() override {
        _impl->hostSync();
    }

private:
    // `_lib` is declared before `_impl` so `_impl` is always destroyed before unloading the shared library.
    std::shared_ptr<void> _lib;
    std::shared_ptr<vm::IExecutionContext> _impl;
};

class LoadedRuntime final : public vm::IRuntime {
public:
    LoadedRuntime(std::shared_ptr<vm::IRuntime> impl, std::shared_ptr<void> lib)
        : _lib(std::move(lib)),
          _impl(std::move(impl)) {}

    ~LoadedRuntime() override {
        _impl.reset();
    }

    const std::optional<vm::NetworkMetadata>& metadata() const noexcept override {
        return _impl->metadata();
    }

    uint32_t numSubGraphs() const noexcept override {
        return _impl->numSubGraphs();
    }

    uint32_t numGraphArgs() const noexcept override {
        return _impl->numGraphArgs();
    }

    std::shared_ptr<vm::IExecutionContext> createExecutionContext(const vm::ExecutionContextConfig& config) override {
        return std::make_shared<LoadedExecutionContext>(_impl->createExecutionContext(config), _lib);
    }

private:
    // `_lib` is declared before `_impl` so `_impl` is always destroyed before unloading the shared library.
    std::shared_ptr<void> _lib;
    std::shared_ptr<vm::IRuntime> _impl;
};
}  // namespace

NPUVMRuntimeApi::NPUVMRuntimeApi(std::string_view libName) {
    const std::string_view baseName = libName.empty() ? VM_RUNTIME_NAME : libName;
    try {
        auto libPath =
            ov::util::make_plugin_library_name(ov::util::get_ov_lib_path(), std::string(baseName) + OV_BUILD_POSTFIX);
        _lib = ov::util::load_shared_object(libPath);
    } catch (const std::runtime_error& error) {
        OPENVINO_THROW("Failed to load NPU runtime library '", baseName, "': ", error.what());
    }

    try {
        _createRuntime = reinterpret_cast<vm::CreateRuntimeFn>(ov::util::get_symbol(_lib, vm::CREATE_RUNTIME_SYMBOL));
    } catch (const std::runtime_error& error) {
        OPENVINO_THROW("Failed to resolve required symbol in NPU runtime library '", baseName, "': ", error.what());
    }
}

void NPUVMRuntimeApi::initializeFromBlob(const void* data, size_t size) {
    const size_t headerSize = std::min(size, size_t{20});
    const std::string_view header(static_cast<const char*>(data), headerSize);

    if (header.find("NPUByte\x00") == std::string_view::npos) {
        OPENVINO_THROW("Non-NPUByte blob detected");
    }

    initialize(VM_RUNTIME_NAME);
}

void NPUVMRuntimeApi::initialize(std::string_view libName) {
    const std::string resolvedName{libName.empty() ? VM_RUNTIME_NAME : libName};
    if (g_instanceCreated) {
        if (g_libName != resolvedName) {
            OPENVINO_THROW("NPUVMRuntimeApi is already initialized with '",
                           g_libName,
                           "', cannot reinitialize with '",
                           resolvedName,
                           "'");
        }
        // Same library — idempotent, nothing to do.
        return;
    }
    g_libName = resolvedName;
}

const std::shared_ptr<NPUVMRuntimeApi>& NPUVMRuntimeApi::getInstance() {
    static std::shared_ptr<NPUVMRuntimeApi> instance = std::make_shared<NPUVMRuntimeApi>(g_libName);
    g_instanceCreated = true;
    return instance;
}

std::shared_ptr<vm::IRuntime> NPUVMRuntimeApi::createRuntime(vm::Span<const uint8_t> blob,
                                                             const vm::RuntimeConfig& config) {
    return getInstance()->create(blob, config);
}

std::shared_ptr<vm::IRuntime> NPUVMRuntimeApi::create(vm::Span<const uint8_t> blob,
                                                      const vm::RuntimeConfig& config) const {
    OPENVINO_ASSERT(_createRuntime != nullptr, "VM runtime factory symbol is not loaded");
    std::shared_ptr<vm::IRuntime> runtime;
    _createRuntime(blob, config, runtime);
    OPENVINO_ASSERT(runtime != nullptr, "Failed to create VM runtime instance");
    return std::make_shared<LoadedRuntime>(std::move(runtime), _lib);
}

}  // namespace intel_npu
