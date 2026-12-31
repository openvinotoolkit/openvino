// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief Narrow GPU SPI for runtime extensions. No Intel GPU plugin internal types are exposed.
 * @file openvino/runtime/extension/gpu_extension_api.hpp
 *
 * A runtime extension for the GPU plugin is an ov::intel_gpu::ext::GpuExtension whose bind() registers, through one
 * IGpuExtensionRegistry, any mix of:
 *  - kernel providers (IGpuKernelProvider): multi-stage OpenCL kernels for an operation type;
 *  - plugin-side transformations (IGpuPassRegistry): passes injected into the GPU transformation pipeline.
 * An extension that registers passes must also return a non-empty content_hash().
 *
 * Passes run only for a compilation that sets ov::internal::enable_runtime_extension_passes
 * (ENABLE_RUNTIME_EXTENSION_PASSES), so loading an extension does not change other compilations. A pass must only
 * rewrite subgraphs it fully recognizes.
 *
 * Compatibility: this header is a source-level contract between one OpenVINO release and the extension binary that is
 * rebuilt for it, not a binary-stable interface across releases. The extension must be built for the same OpenVINO
 * major.minor (and, on Linux, the same patch: libopenvino.so is pinned by its SONAME) and with a matching toolchain ABI
 * fingerprint, so the layout of the types below may change from release to release. The only persistent surfaces are
 * extension_abi.h (the C ABI handshake) and the ve<N> operation versions (IR). The external_op attribute encoding is
 * not one of them: it exists only inside GPU compiled models, which are bound to the runtime build.
 */

#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/extension.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/pass/manager.hpp"

namespace ov::intel_gpu::ext {

// ----------------------------------------------------------------------------------------------------------------
// Data description
// ----------------------------------------------------------------------------------------------------------------

/// @brief GPU architecture family (mirrors the plugin architecture enumeration, plugin owns the mapping).
enum class GpuArch : uint32_t { UNKNOWN = 0, GEN9, GEN11, XE_LP, XE_HP, XE_HPG, XE_HPC, XE2, XE3, XE3P };

/// @brief Tensor description. Tensors passed to kernels are always dense (no padding) in planar (bfyx-like) order.
/// @details A dynamic dimension is only possible in NodeView at compile time. It is never read as a value: query it with
/// is_dynamic(i), and read a dimension with static_dim(i) / element_count() only where it must be known.
struct TensorDesc {
    TensorDesc() = default;
    /// @brief A dimension of -1 is dynamic.
    TensorDesc(ov::element::Type type, std::vector<int64_t> dims) : type(type), m_dims(std::move(dims)) {}

    ov::element::Type type = ov::element::dynamic;

    /// @brief Number of dimensions. The rank is always known (a model with dynamic rank is not supported).
    size_t rank() const {
        return m_dims.size();
    }
    /// @brief Whether dimension `i` is dynamic (unknown until run time).
    bool is_dynamic(size_t i) const {
        OPENVINO_ASSERT(i < m_dims.size(), "TensorDesc: dimension ", i, " is out of range for rank ", m_dims.size());
        return m_dims[i] < 0;
    }
    bool is_static() const {
        for (auto d : m_dims) {
            if (d < 0) {
                return false;
            }
        }
        return true;
    }
    /// @brief A dimension that must be known where it is read (e.g. a JIT define in make_stages()).
    /// Throws for a dynamic or out-of-range dimension instead of yielding a placeholder.
    int64_t static_dim(size_t i) const {
        OPENVINO_ASSERT(i < m_dims.size() && m_dims[i] >= 0, "TensorDesc: dimension ", i, " is not static");
        return m_dims[i];
    }
    /// @brief Number of elements. Throws for a dynamic dimension instead of yielding a placeholder.
    size_t element_count() const {
        size_t n = 1;
        for (size_t i = 0; i < m_dims.size(); i++) {
            n *= static_cast<size_t>(static_dim(i));
        }
        return n;
    }

private:
    std::vector<int64_t> m_dims;  ///< -1 marks a dynamic dimension (only possible in NodeView at compile time)
};

/// @brief Device capabilities relevant for kernel selection.
struct DeviceCaps {
    GpuArch arch = GpuArch::UNKNOWN;
    bool supports_fp16 = false;
    bool supports_bf16 = false;
    bool supports_immad = false;
    bool cm_jit_supported = false;
    bool use_cm = false;  ///< CM usage is allowed by the plugin configuration
    std::string device_name;
};

/// @brief Compile time view of an operation instance. Fully serializable (used to rebuild impls on cache import).
/// @details Field validity per callback: `provider_id`, `attrs`, `inputs` and `device` are valid in every callback.
/// `outputs` is empty in infer_outputs() (the output descriptors are its result) and valid in all other callbacks.
struct NodeView {
    std::string provider_id;
    /// Operation attributes, with the canonical types of openvino/runtime/extension/op_attributes.hpp
    ov::AnyMap attrs;
    std::vector<TensorDesc> inputs;
    std::vector<TensorDesc> outputs;  ///< empty in infer_outputs(), see above
    DeviceCaps device;
};

/// @brief Host copy of a (small) input tensor requested through IGpuKernelProvider::host_read_inputs().
struct HostValue {
    uint32_t input_idx = 0;
    ov::element::Type type = ov::element::dynamic;
    std::vector<uint8_t> bytes;

    template <typename T>
    T as_scalar(size_t idx = 0) const {
        if (type == ov::element::i64) {
            return static_cast<T>(read<int64_t>(idx));
        } else if (type == ov::element::i32) {
            return static_cast<T>(read<int32_t>(idx));
        } else if (type == ov::element::u32) {
            return static_cast<T>(read<uint32_t>(idx));
        } else if (type == ov::element::u64) {
            return static_cast<T>(read<uint64_t>(idx));
        } else if (type == ov::element::f32) {
            return static_cast<T>(read<float>(idx));
        } else if (type == ov::element::f16) {
            return static_cast<T>(read<ov::float16>(idx));
        } else if (type == ov::element::bf16) {
            return static_cast<T>(read<ov::bfloat16>(idx));
        } else if (type == ov::element::u8 || type == ov::element::boolean) {
            return static_cast<T>(read<uint8_t>(idx));
        } else if (type == ov::element::i8) {
            return static_cast<T>(read<int8_t>(idx));
        }
        OPENVINO_THROW("HostValue::as_scalar: unsupported element type ", type);
    }

private:
    template <typename Elem>
    Elem read(size_t idx) const {
        OPENVINO_ASSERT(idx < bytes.size() / sizeof(Elem),
                        "HostValue::as_scalar: index ",
                        idx,
                        " is out of range for input ",
                        input_idx,
                        " with ",
                        bytes.size() / sizeof(Elem),
                        " elements");
        Elem value;
        std::memcpy(&value, bytes.data() + idx * sizeof(Elem), sizeof(Elem));
        return value;
    }
};

/// @brief Execution time view: all dimensions are static.
struct RuntimeView : NodeView {
    std::vector<HostValue> host_inputs;

    const HostValue* host_input(uint32_t input_idx) const {
        for (const auto& v : host_inputs) {
            if (v.input_idx == input_idx) {
                return &v;
            }
        }
        return nullptr;
    }
};

/// @brief Kind of a kernel argument.
/// @details INPUT arguments are read only: a kernel must not write them. INOUT is an input that the kernel also writes
/// in place (for example a KV cache updated by the operation). Only an argument declared INOUT may be written.
enum class ArgKind : uint8_t { INPUT = 0, OUTPUT = 1, INTERNAL = 2, SCALAR = 3, INOUT = 4 };

/// @brief Kernel argument binding. `index` is the input / output / internal buffer / scalar index.
struct ArgBinding {
    ArgKind kind = ArgKind::INPUT;
    uint32_t index = 0;
};

/// @brief Scalar kernel argument value.
struct Scalar {
    enum class Type : uint8_t { i32, u32, f32, i64, u64 };
    Type type = Type::u32;
    union {
        int32_t i32;
        uint32_t u32;
        float f32;
        int64_t i64;
        uint64_t u64;
    } v{};

    static Scalar make_i32(int32_t x) {
        Scalar s;
        s.type = Type::i32;
        s.v.i32 = x;
        return s;
    }
    static Scalar make_u32(uint32_t x) {
        Scalar s;
        s.type = Type::u32;
        s.v.u32 = x;
        return s;
    }
    static Scalar make_f32(float x) {
        Scalar s;
        s.type = Type::f32;
        s.v.f32 = x;
        return s;
    }
    static Scalar make_i64(int64_t x) {
        Scalar s;
        s.type = Type::i64;
        s.v.i64 = x;
        return s;
    }
    static Scalar make_u64(uint64_t x) {
        Scalar s;
        s.type = Type::u64;
        s.v.u64 = x;
        return s;
    }
};

/// @brief Internal (scratch) device buffer used by the stages of one execution.
struct BufferSpec {
    size_t elements = 0;
    ov::element::Type type = ov::element::f32;
};

/// @brief Kernel language: OpenCL C or C for Metal (CM) sources compiled at runtime.
/// CM requires DeviceCaps::use_cm and DeviceCaps::cm_jit_supported; the plugin adds the "-cmc" build option itself.
enum class KernelLanguage : uint8_t { OCL = 0, CM = 1 };

/// @brief One kernel (stage) of an operation implementation.
struct StageSpec {
    std::string name;  ///< Stable identifier; used to rebuild the stage when a compiled model is imported
    KernelLanguage language = KernelLanguage::OCL;
    /// Self-contained kernel source (no unresolved "..." includes). The kernel function must be named KERNEL_NAME;
    /// the plugin defines KERNEL_NAME as a unique entry point name.
    std::string source;
    std::vector<std::pair<std::string, std::string>> defines;  ///< JIT constants: #define first second
    std::string build_options;
    std::vector<ArgBinding> args;  ///< Kernel arguments in declaration order
};

/// @brief Dispatch parameters of one stage for one execution.
struct DispatchSpec {
    std::array<size_t, 3> gws{1, 1, 1};
    std::array<size_t, 3> lws{1, 1, 1};
    std::vector<Scalar> scalars;  ///< Values of ArgKind::SCALAR arguments, indexed by ArgBinding::index
};

// ----------------------------------------------------------------------------------------------------------------
// Kernel provider
// ----------------------------------------------------------------------------------------------------------------

/**
 * @brief Implements one operation type on GPU.
 *
 * All methods must be thread safe and free of global mutable state. Methods only see NodeView / RuntimeView so that
 * an implementation can be recreated after a compiled model is imported from cache.
 */
class IGpuKernelProvider {
public:
    virtual ~IGpuKernelProvider() = default;

    /// @brief Hash of kernel sources and provider logic. A mismatch invalidates cached compiled models that contain
    /// the operation (it is stored in exported blobs and checked on import). The logic of the passes of the same
    /// extension is covered by GpuExtension::content_hash() and is not part of this hash.
    virtual std::string content_hash() const = 0;

    /// @brief Returns true if this provider can execute the node on the device described in `view`.
    virtual bool validate(const NodeView& view) const = 0;

    /// @brief Output descriptors computed from input descriptors (must not depend on input values).
    /// `view.outputs` is empty; `view.provider_id`, `view.attrs`, `view.inputs` and `view.device` are valid. Dynamic
    /// input dimensions are dynamic (query with is_dynamic(i)).
    virtual std::vector<TensorDesc> infer_outputs(const NodeView& view) const = 0;

    /// @brief Inputs whose values must be copied to the host before each execution (small tensors only).
    /// @note Declaring any host input makes dispatch() run on every execution (for every stage), not only when the
    /// shapes change.
    /// @note Cost: the plugin waits for the producers of these inputs (the event of the producer on an out-of-order
    /// queue; on an in-order queue the queue is drained unless the copy is already blocking) and performs a
    /// device -> host transfer before every execution, so the stream is synchronized once per execution. Keep the list
    /// short and the tensors tiny.
    virtual std::vector<uint32_t> host_read_inputs(const NodeView& /*view*/) const {
        return {};
    }

    /// @brief Indices of the inputs that any stage returned by make_stages() may bind as ArgKind::INOUT.
    /// @details The plugin binds these inputs to the memory of the caller, because a kernel that writes an input in place
    /// must reach the buffer the caller holds (an updated KV cache, for example). A value written to an input that this
    /// list does not declare is lost: the plugin is free to bind such an input to a copy. Hence the list must name every
    /// input index used with ArgKind::INOUT by any stage and by any execution order, regardless of the shapes and
    /// attributes of the node; the plugin rejects any undeclared ArgKind::INOUT binding (at compilation for static
    /// shapes, or at implementation creation on first inference for dynamic shapes). These inputs must be produced
    /// directly by a Parameter or by the only consumer of a ReadValue, and an infer request must bind them without a copy.
    virtual std::vector<uint32_t> inout_inputs(const NodeView& /*view*/) const {
        return {};
    }

    /// @brief Kernels of the implementation for this node instance.
    /// @details For a node with dynamic dimensions (see is_dynamic(i)) the plugin builds the stages once and reuses them
    /// for every later shape. Sources, defines, build options and argument lists must therefore not depend on a
    /// dynamic dimension: pass such extents as scalars from dispatch(). A provider that cannot do so must return
    /// false from validate() for that view.
    virtual std::vector<StageSpec> make_stages(const NodeView& view) const = 0;

    /// @brief Internal buffers for one execution. Sizes must depend on shapes and attributes only:
    /// `view.host_inputs` is empty here (host values are only available in dispatch() and execution_order()).
    virtual std::vector<BufferSpec> internal_buffers(const RuntimeView& /*view*/) const {
        return {};
    }

    /// @brief Indices of stages to execute, in order (at least one). Default: all stages.
    virtual std::vector<uint32_t> execution_order(const RuntimeView& /*view*/, size_t n_stages) const {
        std::vector<uint32_t> order(n_stages);
        std::iota(order.begin(), order.end(), 0u);
        return order;
    }

    /// @brief Dispatch parameters for one stage.
    virtual void dispatch(uint32_t stage_idx, const RuntimeView& view, DispatchSpec& out) const = 0;
};

/// @brief Registry the plugin passes to IGpuExtensionRegistry (via GpuExtension::bind()).
class IGpuKernelRegistry {
public:
    virtual ~IGpuKernelRegistry() = default;
    /// @brief Registers the kernel provider of an extension operation.
    /// @note The GPU plugin looks up built-in operation factories first (along the parent type chain): a provider is used
    ///       only for operations without a built-in factory. Registering a provider for an OpenVINO operation type
    ///       succeeds but the provider is never called. To change how an OpenVINO operation is executed, rewrite it into
    ///       an extension operation with a plugin pass (IGpuPassRegistry).
    /// @param op_type Operation type implemented by the provider
    /// @param provider Kernel provider, must not be null
    /// @param error Set to the concrete conflict (operation type already registered) on failure
    /// @return false if the provider is null or the operation type is already registered in this batch
    virtual bool register_provider(const ov::DiscreteTypeInfo& op_type,
                                   std::shared_ptr<const IGpuKernelProvider> provider,
                                   std::string& error) = 0;
};

// ----------------------------------------------------------------------------------------------------------------
// Plugin-side transformations
// ----------------------------------------------------------------------------------------------------------------

/// @brief Injection points inside the GPU plugin transformation pipeline (core/common passes are not extensible).
enum class GpuPassStage : uint32_t {
    PRE_GPU_TRANSFORMATIONS = 0,  ///< beginning of the GPU pipeline; the only supported stage
};

/// @brief Read-only device / compilation context passed to pass callbacks.
struct GpuPassContext {
    ov::element::Type inference_precision = ov::element::dynamic;
    DeviceCaps device;
};

using GpuPassRegisterFn = std::function<void(ov::pass::Manager& manager, const GpuPassContext& ctx)>;

/// @brief Description of one pass injected into the GPU pipeline.
struct GpuPassDescriptor {
    std::string name;  ///< Unique pass identifier; also an input of the pass fingerprint
    GpuPassStage stage = GpuPassStage::PRE_GPU_TRANSFORMATIONS;
    /// Execution order within a stage, across all extensions: lower runs first, ties are broken by `name`. Also an
    /// input of the pass fingerprint.
    int32_t priority = 0;
    GpuPassRegisterFn register_fn;
};

/// @brief Registry the plugin passes to IGpuExtensionRegistry (via GpuExtension::bind()).
class IGpuPassRegistry {
public:
    virtual ~IGpuPassRegistry() = default;
    /// @brief Injects a pass at the stage given by `desc`.
    /// @param desc Pass description (non-empty name, supported stage, non-null register_fn)
    /// @param error Set to the concrete conflict (duplicate pass name, unsupported stage) on failure
    virtual bool register_pass(GpuPassDescriptor desc, std::string& error) = 0;
};

/// @brief Registry the plugin passes to GpuExtension::bind(): kernel providers and passes of one extension.
class IGpuExtensionRegistry : public IGpuKernelRegistry, public IGpuPassRegistry {};

/// @brief Base class of the runtime extensions of the GPU plugin.
class GpuExtension : public ov::Extension {
public:
    OPENVINO_RTTI("ov::intel_gpu::ext::GpuExtension", "gpu_spi_1", ov::Extension);

    /// @brief Hash of the sources of every pass of the extension. An extension that registers passes must return a
    /// non-empty value: it is part of the pass fingerprint stored in exported compiled models, so that a changed pass
    /// is never served from cache. A kernel-only extension keeps the default.
    virtual const char* content_hash() const noexcept {
        return "";
    }

    /// @brief Registers the kernel providers and passes of the extension.
    /// @param error Set to the concrete binding error on failure
    virtual bool bind(IGpuExtensionRegistry& registry, std::string& error) const = 0;
};

}  // namespace ov::intel_gpu::ext
