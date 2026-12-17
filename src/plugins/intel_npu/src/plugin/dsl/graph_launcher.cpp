// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsl/graph_launcher.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#else
#    include <dlfcn.h>
#endif

#include "dsl/kernel_op.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "kernel_wrapper_defines.hpp"
#include "openvino/core/except.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/iasync_infer_request.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/intel_npu/remote_properties.hpp"
#include "openvino/runtime/iremote_context.hpp"

namespace intel_npu::dsl {

namespace {

std::uint32_t rd32(const std::uint8_t* p, bool little) {
    return little ? (std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16) |
                     (std::uint32_t(p[3]) << 24))
                  : ((std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) |
                     std::uint32_t(p[3]));
}

std::uint16_t rd16(const std::uint8_t* p, bool little) {
    return static_cast<std::uint16_t>(little ? (p[0] | (p[1] << 8)) : ((p[0] << 8) | p[1]));
}

// Offset and size of an ELF32 section by name; {0, 0} when there is none. The file is not trusted.
std::pair<std::size_t, std::size_t> elfSection32(const std::uint8_t* elf, std::size_t size, const char* name) {
    OPENVINO_ASSERT(size >= 52 &&
                        std::memcmp(elf,
                                    "\x7f"
                                    "ELF",
                                    4) == 0 &&
                        elf[4] == 1,
                    "DSL: the kernel is not an ELF32 file");
    const bool little = elf[5] == 1;
    const std::size_t shoff = rd32(elf + 0x20, little);
    const std::size_t shentsize = rd16(elf + 0x2E, little);
    const std::size_t shnum = rd16(elf + 0x30, little);
    const std::size_t shstrndx = rd16(elf + 0x32, little);
    OPENVINO_ASSERT(
        shentsize >= 40 && shnum != 0 && shstrndx < shnum && shoff <= size && shnum * shentsize <= size - shoff,
        "DSL: the kernel ELF has a broken section table");
    const auto header = [&](std::size_t index) {
        return elf + shoff + index * shentsize;
    };
    const std::size_t strOffset = rd32(header(shstrndx) + 16, little);
    const std::size_t strSize = rd32(header(shstrndx) + 20, little);
    OPENVINO_ASSERT(strOffset <= size && strSize <= size - strOffset, "DSL: the kernel ELF has a broken string table");
    const std::size_t nameLength = std::strlen(name);
    for (std::size_t i = 0; i < shnum; ++i) {
        const std::size_t nameOffset = rd32(header(i), little);
        if (nameOffset >= strSize) {
            continue;
        }
        const char* sectionName = reinterpret_cast<const char*>(elf + strOffset + nameOffset);
        const std::size_t length = strnlen(sectionName, strSize - nameOffset);
        if (length != nameLength || std::memcmp(sectionName, name, nameLength) != 0) {
            continue;
        }
        const std::size_t offset = rd32(header(i) + 16, little);
        const std::size_t sectionSize = rd32(header(i) + 20, little);
        OPENVINO_ASSERT(offset <= size && sectionSize <= size - offset, "DSL: section ", name, " is out of the file");
        return {offset, sectionSize};
    }
    return {0, 0};
}

void moduleAnchor() {}

// The file of the library this code is in: the NPU compiler loads it as the extension that knows the DslKernel op.
std::string thisModulePath() {
#ifdef _WIN32
    HMODULE module = nullptr;
    OPENVINO_ASSERT(
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&moduleAnchor),
                           &module),
        "DSL: cannot find the module of the NPU plugin");
    std::wstring buffer(32768, L'\0');
    const DWORD length = GetModuleFileNameW(module, buffer.data(), static_cast<DWORD>(buffer.size()));
    OPENVINO_ASSERT(length != 0 && length < buffer.size(), "DSL: cannot get the file name of the NPU plugin");
    buffer.resize(length);
    return std::filesystem::path(buffer).string();
#else
    Dl_info info{};
    OPENVINO_ASSERT(dladdr(reinterpret_cast<void*>(&moduleAnchor), &info) != 0 && info.dli_fname != nullptr,
                    "DSL: cannot find the module of the NPU plugin");
    return info.dli_fname;
#endif
}

// A private directory for what the compiler reads by path; removed with the object.
class TempDir final {
public:
    TempDir() {
        std::random_device random;
        for (int attempt = 0; attempt < 8; ++attempt) {
            std::ostringstream name;
            name << "ov_npu_dsl_" << std::hex << ((std::uint64_t(random()) << 32) | random());
            const auto candidate = std::filesystem::temp_directory_path() / name.str();
            std::error_code ec;
            if (std::filesystem::create_directory(candidate, ec) && !ec) {
                std::filesystem::permissions(candidate, std::filesystem::perms::owner_all, ec);
                m_path = candidate;
                return;
            }
        }
        OPENVINO_THROW("DSL: cannot create a temporary directory");
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(m_path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    const std::filesystem::path& path() const {
        return m_path;
    }

private:
    std::filesystem::path m_path;
};

std::string slashes(std::string path) {
    std::replace(path.begin(), path.end(), '\\', '/');
    return path;
}

// A one-op graph around the ELF, compiled by the NPU compiler into an ExternalKernel blob. The blob holds the kernel's
// code, so the files the compiler reads are removed when this returns.
ov::SoPtr<ov::ICompiledModel> compileKernel(const GraphSpec& spec, const std::uint8_t* elf, std::size_t size) {
    TempDir dir;
    const auto elfPath = dir.path() / "kernel.elf";
    const auto xmlPath = dir.path() / "kernel.xml";
    {
        std::ofstream file(elfPath, std::ios::binary);
        file.write(reinterpret_cast<const char*>(elf), static_cast<std::streamsize>(size));
        OPENVINO_ASSERT(file.good(), "DSL: cannot write ", elfPath.string());
    }
    {
        std::ofstream xml(xmlPath);
        xml << "<CustomLayerCollection target=\"NPU\">\n  <CustomLayer name=\"" << kKernelOpName << "\">\n"
            << "    <Kernel type=\"PREBUILT\">\n      <Source path=\"" << slashes(elfPath.string()) << "\"/>\n"
            << "      <CompilerOptions uses-dma=\"true\" uses-dpu=\"" << (spec.usesDpu ? "true" : "false") << "\"/>\n"
            << "    </Kernel>\n    <Buffers>\n      <Tensor arg-index=\"0\" type=\"Input\"/>\n"
            << "      <Tensor arg-index=\"0\" type=\"Output\"/>\n"
            << "      <Scratch arg-index=\"2\" location=\"CMX\" size=\"" << spec.scratchBytes << "\"/>\n"
            << "    </Buffers>\n    <Tiling mode=\"REPEATED\"/>\n  </CustomLayer>\n</CustomLayerCollection>\n";
        OPENVINO_ASSERT(xml.good(), "DSL: cannot write ", xmlPath.string());
    }

    auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{1, 1, 1, 128});
    // DMA ops on both sides make the compiler add the cache invalidate before and the cache flush after the SHAVE task
    // (it does so only when a DMA produces the kernel's DDR input or consumes its DDR output)
    auto before = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{parameter->output(0), parameter->output(0)}, 3);
    auto kernel = std::make_shared<DslKernel>(ov::OutputVector{before->output(0)});
    auto after = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{kernel->output(0), kernel->output(0)}, 3);
    auto result = std::make_shared<ov::op::v0::Result>(after->output(0));
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{parameter}, "dsl_kernel");

    ov::AnyMap properties{{"NPU_COMPILER_TYPE", "PLUGIN"},
                          {"NPU_USE_NPUW", "NO"},
                          {"OV_EXTENSION_LIB_PATH", thisModulePath()},
                          {"OV_CUSTOM_KERNEL_CONFIG_PATH", xmlPath.string()}};
    if (spec.compilerBarriers != 0) {
        properties["NPU_MAX_COMPILER_BARRIERS"] = std::to_string(spec.compilerBarriers);
    }
    try {
        return spec.core->compile_model(model, "NPU", properties);
    } catch (const std::exception& e) {
        if (spec.compilerBarriers != 0 && std::string(e.what()).find("NPU_MAX_COMPILER_BARRIERS") != std::string::npos) {
            OPENVINO_THROW("DSL: the NPU compiler does not accept max-compiler-barriers, which the kernel needs: use a "
                           "newer NPU compiler. ",
                           e.what());
        }
        throw;
    }
}

}  // namespace

// ---- device

class GraphDevice::Impl final {
public:
    struct Allocation {
        ov::SoPtr<ov::ITensor> tensor;
        std::size_t size = 0;
        std::uint64_t device = 0;
    };

    explicit Impl(GraphSpec graphSpec) : spec(std::move(graphSpec)) {
        OPENVINO_ASSERT(!spec.deviceKey.empty() && spec.tiles != 0 && spec.shavesPerTile != 0 && spec.core != nullptr,
                        "DSL: the graph device spec is incomplete");
        OPENVINO_ASSERT(spec.tiles * spec.shavesPerTile <= npu::KernelRuntimeMemory::kMaxShaves,
                        "DSL: ",
                        spec.tiles * spec.shavesPerTile,
                        " SHAVEs are more than a kernel can address");
        context = spec.core->get_default_context("NPU");
        level0 = context->get_property().at(ov::intel_npu::l0_context.name()).as<void*>();
    }

    GraphSpec spec;
    ov::SoPtr<ov::IRemoteContext> context;
    void* level0 = nullptr;
    mutable std::mutex mutex;
    std::map<std::uintptr_t, Allocation> allocations;
};

GraphDevice::GraphDevice(GraphSpec spec) : m_impl(std::make_unique<Impl>(std::move(spec))) {}

GraphDevice::~GraphDevice() = default;

const GraphSpec& GraphDevice::spec() const {
    return m_impl->spec;
}

void* GraphDevice::allocate(std::size_t bytes) {
    OPENVINO_ASSERT(bytes != 0, "DSL: an allocation of zero bytes");
    ov::SoPtr<ov::ITensor> tensor = m_impl->context->create_host_tensor(ov::element::u8, ov::Shape{bytes});
    void* ptr = tensor->data();
    void* base = nullptr;
    const auto result =
        intel_npu::zeMemGetAddressRange(static_cast<ze_context_handle_t>(m_impl->level0), ptr, &base, nullptr);
    OPENVINO_ASSERT(result == ZE_RESULT_SUCCESS && base != nullptr, "DSL: zeMemGetAddressRange failed");
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    m_impl->allocations[reinterpret_cast<std::uintptr_t>(ptr)] = {std::move(tensor),
                                                                  bytes,
                                                                  reinterpret_cast<std::uint64_t>(base)};
    return ptr;
}

void GraphDevice::release(void* ptr) {
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    m_impl->allocations.erase(reinterpret_cast<std::uintptr_t>(ptr));
}

std::uint64_t GraphDevice::deviceAddress(const void* ptr) const {
    const auto address = reinterpret_cast<std::uintptr_t>(ptr);
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    auto it = m_impl->allocations.upper_bound(address);
    OPENVINO_ASSERT(it != m_impl->allocations.begin(), "DSL: a pointer that is not in a device allocation");
    --it;
    OPENVINO_ASSERT(address - it->first < it->second.size, "DSL: a pointer that is not in a device allocation");
    return it->second.device + (address - it->first);
}

// ---- kernel

class GraphKernel::Impl final {
public:
    std::string name;
    std::vector<std::uint8_t> argData;  // the kernel's .arg.data, copied to every SHAVE's window at each launch
    ov::SoPtr<ov::ICompiledModel> compiled;
};

GraphKernel::GraphKernel(std::unique_ptr<Impl> impl) : m_impl(std::move(impl)) {}

GraphKernel::~GraphKernel() = default;

const std::string& GraphKernel::name() const {
    return m_impl->name;
}

std::shared_ptr<GraphKernel> GraphDevice::createKernel(const std::string& name,
                                                       const std::uint8_t* elf,
                                                       std::size_t size) {
    OPENVINO_ASSERT(elf != nullptr && size != 0, "DSL: kernel ", name, " has no ELF");
    OPENVINO_ASSERT(m_impl->spec.scratchBytes != 0, "DSL: the CMX scratch size of the kernels is not set");
    const auto [offset, sectionSize] = elfSection32(elf, size, ".arg.data");
    OPENVINO_ASSERT(sectionSize <= sizeof(npu::KernelRuntimeMemory::WindowedData::dataSection),
                    "DSL: .arg.data of kernel ",
                    name,
                    " is too large (",
                    sectionSize,
                    " bytes)");
    auto impl = std::make_unique<GraphKernel::Impl>();
    impl->name = name;
    impl->argData.assign(elf + offset, elf + offset + sectionSize);
    impl->compiled = compileKernel(m_impl->spec, elf, size);
    return std::make_shared<GraphKernel>(std::move(impl));
}

// ---- launch

class GraphLaunch::Impl final {
public:
    Impl(GraphDevice& dev, std::shared_ptr<GraphKernel> graphKernel) : device(dev), kernel(std::move(graphKernel)) {
        const auto& compiled = kernel->impl().compiled;
        const auto& inPort = compiled->inputs().at(0);
        const auto& outPort = compiled->outputs().at(0);
        const auto& context = device.impl().context;
        in = context->create_host_tensor(inPort.get_element_type(), inPort.get_shape());
        out = context->create_host_tensor(outPort.get_element_type(), outPort.get_shape());
        OPENVINO_ASSERT(in->get_byte_size() >= sizeof(npu::KernelInOut),
                        "DSL: the control block does not fit the kernel's input");

        runtime = static_cast<npu::KernelRuntimeMemory*>(device.allocate(sizeof(npu::KernelRuntimeMemory)));
        std::memset(runtime, 0, sizeof(*runtime));
        control = static_cast<npu::KernelInOut*>(in->data());
        std::memset(control, 0, sizeof(*control));
        std::memset(out->data(), 0, out->get_byte_size());
        control->shavesPerTile = static_cast<std::uint8_t>(device.spec().shavesPerTile);
        control->numTiles = static_cast<std::uint8_t>(device.spec().tiles);
        control->runtimeMemoryAddr = device.deviceAddress(runtime);
        control->profilingEnabled = 0;

        request = compiled->create_infer_request();
        request->set_tensor(inPort, in);
        request->set_tensor(outPort, out);
    }

    ~Impl() {
        request.reset();
        in = {};
        out = {};
        device.release(runtime);
    }

    GraphDevice& device;
    std::shared_ptr<GraphKernel> kernel;
    std::shared_ptr<ov::IAsyncInferRequest> request;
    ov::SoPtr<ov::ITensor> in, out;
    npu::KernelRuntimeMemory* runtime = nullptr;
    npu::KernelInOut* control = nullptr;
};

GraphLaunch::GraphLaunch(GraphDevice& device, std::shared_ptr<GraphKernel> kernel)
    : m_impl(std::make_unique<Impl>(device, std::move(kernel))) {}

GraphLaunch::~GraphLaunch() = default;

void GraphLaunch::run(const std::vector<void*>& params) {
    auto& self = *m_impl;
    OPENVINO_ASSERT(params.size() <= npu::KernelRuntimeMemory::kMaxParams, "DSL: too many kernel parameters");
    for (std::size_t i = 0; i < params.size(); ++i) {
        self.runtime->params[i] = self.device.deviceAddress(params[i]);
    }
    const auto& data = self.kernel->impl().argData;
    const auto shaves = self.device.spec().tiles * self.device.spec().shavesPerTile;
    for (std::size_t s = 0; s < shaves; ++s) {
        std::memcpy(self.runtime->windowedData[s].dataSection, data.data(), data.size());
    }
    self.control->numParams = static_cast<std::uint8_t>(params.size());
    self.request->infer();
}

}  // namespace intel_npu::dsl
