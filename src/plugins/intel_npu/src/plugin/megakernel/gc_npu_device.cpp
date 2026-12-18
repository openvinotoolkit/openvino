// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// The NPU as a GraphDevice. It launches only kernels linked with the Generic Compute kernel wrapper: the control block,
// the runtime memory and the .arg.data windows below are that wrapper's ABI (kernel_wrapper_defines.hpp).

#include "megakernel/gc_npu_device.hpp"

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

#include "intel_npu/utils/zero/zero_api.hpp"
#include "kernel_wrapper_defines.hpp"
#include "megakernel/kernel_op.hpp"
#include "openvino/core/except.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/iasync_infer_request.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/intel_npu/remote_properties.hpp"
#include "openvino/runtime/iremote_context.hpp"

namespace intel_npu::megakernel {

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
                    "Megakernel: the kernel is not an ELF32 file");
    const bool little = elf[5] == 1;
    const std::size_t shoff = rd32(elf + 0x20, little);
    const std::size_t shentsize = rd16(elf + 0x2E, little);
    const std::size_t shnum = rd16(elf + 0x30, little);
    const std::size_t shstrndx = rd16(elf + 0x32, little);
    OPENVINO_ASSERT(
        shentsize >= 40 && shnum != 0 && shstrndx < shnum && shoff <= size && shnum * shentsize <= size - shoff,
        "Megakernel: the kernel ELF has a broken section table");
    const auto header = [&](std::size_t index) {
        return elf + shoff + index * shentsize;
    };
    const std::size_t strOffset = rd32(header(shstrndx) + 16, little);
    const std::size_t strSize = rd32(header(shstrndx) + 20, little);
    OPENVINO_ASSERT(strOffset <= size && strSize <= size - strOffset,
                    "Megakernel: the kernel ELF has a broken string table");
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
        OPENVINO_ASSERT(offset <= size && sectionSize <= size - offset,
                        "Megakernel: section ",
                        name,
                        " is out of the file");
        return {offset, sectionSize};
    }
    return {0, 0};
}

void moduleAnchor() {}

// The file of the library this code is in: the NPU compiler loads it as the extension that knows the PrebuiltKernel op.
std::string thisModulePath() {
#ifdef _WIN32
    HMODULE module = nullptr;
    OPENVINO_ASSERT(
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&moduleAnchor),
                           &module),
        "Megakernel: cannot find the module of the NPU plugin");
    std::wstring buffer(32768, L'\0');
    const DWORD length = GetModuleFileNameW(module, buffer.data(), static_cast<DWORD>(buffer.size()));
    OPENVINO_ASSERT(length != 0 && length < buffer.size(), "Megakernel: cannot get the file name of the NPU plugin");
    buffer.resize(length);
    return std::filesystem::path(buffer).string();
#else
    Dl_info info{};
    OPENVINO_ASSERT(dladdr(reinterpret_cast<void*>(&moduleAnchor), &info) != 0 && info.dli_fname != nullptr,
                    "Megakernel: cannot find the module of the NPU plugin");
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
            name << "ov_npu_megakernel_" << std::hex << ((std::uint64_t(random()) << 32) | random());
            const auto candidate = std::filesystem::temp_directory_path() / name.str();
            std::error_code ec;
            if (std::filesystem::create_directory(candidate, ec) && !ec) {
                std::filesystem::permissions(candidate, std::filesystem::perms::owner_all, ec);
                m_path = candidate;
                return;
            }
        }
        OPENVINO_THROW("Megakernel: cannot create a temporary directory");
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
ov::SoPtr<ov::ICompiledModel> compileKernel(const GraphSpec& spec,
                                            ov::ICore& core,
                                            const std::uint8_t* elf,
                                            std::size_t size) {
    TempDir dir;
    const auto elfPath = dir.path() / "kernel.elf";
    const auto xmlPath = dir.path() / "kernel.xml";
    {
        std::ofstream file(elfPath, std::ios::binary);
        file.write(reinterpret_cast<const char*>(elf), static_cast<std::streamsize>(size));
        OPENVINO_ASSERT(file.good(), "Megakernel: cannot write ", elfPath.string());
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
        OPENVINO_ASSERT(xml.good(), "Megakernel: cannot write ", xmlPath.string());
    }

    auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{1, 1, 1, 128});
    // DMA ops on both sides make the compiler add the cache invalidate before and the cache flush after the SHAVE task
    // (it does so only when a DMA produces the kernel's DDR input or consumes its DDR output)
    auto before = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{parameter->output(0), parameter->output(0)}, 3);
    auto kernel = std::make_shared<PrebuiltKernel>(ov::OutputVector{before->output(0)});
    auto after = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{kernel->output(0), kernel->output(0)}, 3);
    auto result = std::make_shared<ov::op::v0::Result>(after->output(0));
    auto model =
        std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{parameter}, "prebuilt_kernel");

    ov::AnyMap properties{{"NPU_COMPILER_TYPE", "PLUGIN"},
                          {"NPU_USE_NPUW", "NO"},
                          {"OV_EXTENSION_LIB_PATH", thisModulePath()},
                          {"OV_CUSTOM_KERNEL_CONFIG_PATH", xmlPath.string()}};
    if (spec.compilerBarriers != 0) {
        properties["NPU_MAX_COMPILER_BARRIERS"] = std::to_string(spec.compilerBarriers);
    }
    try {
        return core.compile_model(model, "NPU", properties);
    } catch (const std::exception& e) {
        if (spec.compilerBarriers != 0 &&
            std::string(e.what()).find("NPU_MAX_COMPILER_BARRIERS") != std::string::npos) {
            OPENVINO_THROW(
                "Megakernel: the NPU compiler does not accept max-compiler-barriers, which the kernel needs: use a "
                "newer NPU compiler. ",
                e.what());
        }
        throw;
    }
}

}  // namespace

namespace {

// ---- device

class NpuDevice final : public GraphDevice {
public:
    explicit NpuDevice(GraphSpec spec, ov::ICore* core) : m_spec(std::move(spec)), m_core(core) {
        OPENVINO_ASSERT(
            !m_spec.deviceKey.empty() && m_spec.tiles != 0 && m_spec.shavesPerTile != 0 && m_core != nullptr,
            "Megakernel: the graph device spec is incomplete");
        OPENVINO_ASSERT(m_spec.tiles * m_spec.shavesPerTile <= npu::KernelRuntimeMemory::kMaxShaves,
                        "Megakernel: ",
                        m_spec.tiles * m_spec.shavesPerTile,
                        " SHAVEs are more than a kernel can address");
        m_context = m_core->get_default_context("NPU");
        m_level0 = m_context->get_property().at(ov::intel_npu::l0_context.name()).as<void*>();
    }

    const GraphSpec& spec() const override {
        return m_spec;
    }
    const ov::SoPtr<ov::IRemoteContext>& context() const {
        return m_context;
    }

    void* allocate(std::size_t bytes) override {
        OPENVINO_ASSERT(bytes != 0, "Megakernel: an allocation of zero bytes");
        ov::SoPtr<ov::ITensor> tensor = m_context->create_host_tensor(ov::element::u8, ov::Shape{bytes});
        void* ptr = tensor->data();
        void* base = nullptr;
        const auto result =
            intel_npu::zeMemGetAddressRange(static_cast<ze_context_handle_t>(m_level0), ptr, &base, nullptr);
        OPENVINO_ASSERT(result == ZE_RESULT_SUCCESS && base != nullptr, "Megakernel: zeMemGetAddressRange failed");
        std::lock_guard<std::mutex> lock(m_mutex);
        m_allocations[reinterpret_cast<std::uintptr_t>(ptr)] = {std::move(tensor),
                                                                bytes,
                                                                reinterpret_cast<std::uint64_t>(base)};
        return ptr;
    }

    void release(void* ptr) override {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_allocations.erase(reinterpret_cast<std::uintptr_t>(ptr));
    }

    std::uint64_t deviceAddress(const void* ptr) const override {
        const auto address = reinterpret_cast<std::uintptr_t>(ptr);
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_allocations.upper_bound(address);
        OPENVINO_ASSERT(it != m_allocations.begin(), "Megakernel: a pointer that is not in a device allocation");
        --it;
        OPENVINO_ASSERT(address - it->first < it->second.size,
                        "Megakernel: a pointer that is not in a device allocation");
        return it->second.device + (address - it->first);
    }

    std::shared_ptr<GraphKernel> createKernel(const std::string& name,
                                              const std::uint8_t* elf,
                                              std::size_t size) override;

    std::size_t maxParameters() const override {
        return npu::KernelRuntimeMemory::kMaxParams;
    }

private:
    struct Allocation {
        ov::SoPtr<ov::ITensor> tensor;
        std::size_t size = 0;
        std::uint64_t device = 0;
    };

    GraphSpec m_spec;
    ov::ICore* m_core = nullptr;  // graphs are compiled through it
    ov::SoPtr<ov::IRemoteContext> m_context;
    void* m_level0 = nullptr;
    mutable std::mutex m_mutex;
    std::map<std::uintptr_t, Allocation> m_allocations;
};

// ---- kernel

class NpuKernel final : public GraphKernel, public std::enable_shared_from_this<NpuKernel> {
public:
    NpuKernel(NpuDevice& device,
              std::string name,
              std::vector<std::uint8_t> argData,
              ov::SoPtr<ov::ICompiledModel> compiled)
        : m_device(device),
          m_name(std::move(name)),
          m_argData(std::move(argData)),
          m_compiled(std::move(compiled)) {}

    const std::string& name() const override {
        return m_name;
    }
    std::unique_ptr<GraphLaunch> createLaunch() override;

    NpuDevice& device() const {
        return m_device;
    }
    const std::vector<std::uint8_t>& argData()
        const {  // the kernel's .arg.data, copied to every SHAVE's window at each launch
        return m_argData;
    }
    const ov::SoPtr<ov::ICompiledModel>& compiled() const {
        return m_compiled;
    }

private:
    NpuDevice& m_device;
    std::string m_name;
    std::vector<std::uint8_t> m_argData;
    ov::SoPtr<ov::ICompiledModel> m_compiled;
};

std::shared_ptr<GraphKernel> NpuDevice::createKernel(const std::string& name,
                                                     const std::uint8_t* elf,
                                                     std::size_t size) {
    OPENVINO_ASSERT(elf != nullptr && size != 0, "Megakernel: kernel ", name, " has no ELF");
    OPENVINO_ASSERT(m_spec.scratchBytes != 0, "Megakernel: the CMX scratch size of the kernels is not set");
    const auto [offset, sectionSize] = elfSection32(elf, size, ".arg.data");
    OPENVINO_ASSERT(sectionSize <= sizeof(npu::KernelRuntimeMemory::WindowedData::dataSection),
                    "Megakernel: .arg.data of kernel ",
                    name,
                    " is too large (",
                    sectionSize,
                    " bytes)");
    return std::make_shared<NpuKernel>(*this,
                                       name,
                                       std::vector<std::uint8_t>(elf + offset, elf + offset + sectionSize),
                                       compileKernel(m_spec, *m_core, elf, size));
}

// ---- launch

// One launch context of a kernel: its control block, runtime memory and infer request.
class NpuLaunch final : public GraphLaunch {
public:
    explicit NpuLaunch(std::shared_ptr<NpuKernel> kernel) : m_kernel(std::move(kernel)), m_device(m_kernel->device()) {
        const auto& compiled = m_kernel->compiled();
        const auto& inPort = compiled->inputs().at(0);
        const auto& outPort = compiled->outputs().at(0);
        const auto& context = m_device.context();
        m_in = context->create_host_tensor(inPort.get_element_type(), inPort.get_shape());
        m_out = context->create_host_tensor(outPort.get_element_type(), outPort.get_shape());
        OPENVINO_ASSERT(m_in->get_byte_size() >= sizeof(npu::KernelInOut),
                        "Megakernel: the control block does not fit the kernel's input");

        m_runtime = static_cast<npu::KernelRuntimeMemory*>(m_device.allocate(sizeof(npu::KernelRuntimeMemory)));
        std::memset(m_runtime, 0, sizeof(*m_runtime));
        m_control = static_cast<npu::KernelInOut*>(m_in->data());
        std::memset(m_control, 0, sizeof(*m_control));
        std::memset(m_out->data(), 0, m_out->get_byte_size());
        m_control->shavesPerTile = static_cast<std::uint8_t>(m_device.spec().shavesPerTile);
        m_control->numTiles = static_cast<std::uint8_t>(m_device.spec().tiles);
        m_control->runtimeMemoryAddr = m_device.deviceAddress(m_runtime);
        m_control->profilingEnabled = 0;

        m_request = compiled->create_infer_request();
        m_request->set_tensor(inPort, m_in);
        m_request->set_tensor(outPort, m_out);
    }

    ~NpuLaunch() override {
        m_request.reset();
        m_in = {};
        m_out = {};
        m_device.release(m_runtime);
    }

    // The wrapper's return code (KernelInOut::wrapperRetCode) is not read: the wrapper writes only 0 to it, and the
    // output passes through a DMA concat, so a "not written" marker cannot be set beforehand. The kernel's status area
    // says which SHAVE failed (TableContract::verifyStatus).
    void run(const std::vector<void*>& params) override {
        OPENVINO_ASSERT(params.size() <= npu::KernelRuntimeMemory::kMaxParams,
                        "Megakernel: too many kernel parameters");
        for (std::size_t i = 0; i < params.size(); ++i) {
            m_runtime->params[i] = m_device.deviceAddress(params[i]);
        }
        const auto& data = m_kernel->argData();
        const auto shaves = m_device.spec().tiles * m_device.spec().shavesPerTile;
        for (std::size_t s = 0; s < shaves; ++s) {
            std::memcpy(m_runtime->windowedData[s].dataSection, data.data(), data.size());
        }
        m_control->numParams = static_cast<std::uint8_t>(params.size());
        m_request->infer();
    }

private:
    std::shared_ptr<NpuKernel> m_kernel;
    NpuDevice& m_device;
    std::shared_ptr<ov::IAsyncInferRequest> m_request;
    ov::SoPtr<ov::ITensor> m_in, m_out;
    npu::KernelRuntimeMemory* m_runtime = nullptr;
    npu::KernelInOut* m_control = nullptr;
};

std::unique_ptr<GraphLaunch> NpuKernel::createLaunch() {
    return std::make_unique<NpuLaunch>(shared_from_this());
}

}  // namespace

DeviceFactory gcNpuDeviceFactory(ov::ICore* core) {
    return [core](const GraphSpec& spec) -> std::unique_ptr<GraphDevice> {
        return std::make_unique<NpuDevice>(spec, core);
    };
}

}  // namespace intel_npu::megakernel
