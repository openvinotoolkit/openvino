// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "lazy_tensor.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <variant>

#ifdef __ANDROID__
#    include <fcntl.h>
#    include <unistd.h>
#endif

#include "logging.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/reference/convert.hpp"
#include "openvino/runtime/intel_npu/remote_properties.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/file_util.hpp"
#include "openvino/util/mmap_object.hpp"
#include "orc.hpp"
#include "util.hpp"
#include "weight_sharing_tensor_view.hpp"

using ov::npuw::weights::LazyTensor;

namespace ov {
namespace npuw {
namespace weights {

// The default strategy: a new host tensor allocated in the remote context of the device
struct HostTensorAllocation : public LazyTensor::MetaTensorAllocationStrategy {
    ov::SoPtr<ov::ITensor> operator()(ov::SoPtr<ov::IRemoteContext> ctx, const LazyTensor::Meta& meta) const override {
        LOG_DEBUG("LazyTensor: allocating a host tensor for shape: " << meta.shape << ", type: " << meta.type);
        NPUW_ASSERT(ctx && "HostTensorAllocation requires a remote context");
        return ctx->create_host_tensor(meta.type, meta.shape);
    }
};

// The strategy of a shared weight (a shared Const): the memory of the shared weight is imported into the device
// as a remote tensor, no allocation and no copy. The created tensor is a WeightSharingTensorView aggregating the shared
// view (host) and the remote tensor (device). If the device refuses the import, the strategy falls back to
// HostTensorAllocation entirely: the caller gets a new host tensor and handles it as any host allocation (it copies
// the evaluated weight into it).
struct RemoteTensorAllocation : public LazyTensor::MetaTensorAllocationStrategy {
    RemoteTensorAllocation(ov::Tensor shared_view, ov::AnyMap shared_view_params)
        : m_shared_view(std::move(shared_view)),
          m_shared_view_params(std::move(shared_view_params)) {}

    ov::SoPtr<ov::ITensor> operator()(ov::SoPtr<ov::IRemoteContext> ctx, const LazyTensor::Meta& meta) const override {
        NPUW_ASSERT(ctx && "RemoteTensorAllocation requires a remote context");
        NPUW_ASSERT(m_shared_view.get_element_type() == meta.type && m_shared_view.get_shape() == meta.shape);
        try {
            // The public remote-context route, so that no level-zero header is needed here.
            // TODO: NPU properties only: other devices need their own import parameters.
            // Level Zero imports only whole standard pages: the imported size must be a multiple of the standard
            // page size even if the weight is not. The memory up to the next page boundary belongs to the same
            // allocation: the copied shared sources are padded to whole pages, a file mapping covers whole pages.
            const std::size_t byte_size = m_shared_view.get_byte_size();
            const std::size_t import_size = (byte_size + kStandardPageSize - 1) / kStandardPageSize * kStandardPageSize;
            ov::AnyMap params = {{ov::intel_npu::mem_type.name(), ov::intel_npu::MemType::CPU_VA},
                                 {ov::intel_npu::mem_handle.name(), const_cast<void*>(m_shared_view.data())},
                                 {ov::intel_npu::import_size.name(), import_size},
                                 // TODO/REVIEW: INPUT is NOT a read-only import: Level Zero imports an input with the
                                 // write-combined bias (ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED). If the driver
                                 // applies it to the imported pages, the host reads of the shared view (data()) are
                                 // slow: pass INPUT only for the weights the host does not read.
                                 {ov::intel_npu::tensor_type.name(), ov::intel_npu::TensorType::INPUT}};
            LOG_INFO("LazyTensor: importing a shared weight: " << m_shared_view.data() << ", size: " << byte_size
                                                               << ", import size: " << import_size);
            auto remote = ctx->create_tensor(meta.type, meta.shape, params);
            // The remote tensor does not own the imported memory: the source of the view does. A device may keep the
            // remote tensor longer than the WeightSharingTensorView (set_tensor()): it owns the source as well.
            const auto view = ov::get_tensor_impl(m_shared_view);
            auto owner =
                std::make_shared<std::pair<std::shared_ptr<void>, std::shared_ptr<void>>>(remote._so, view._so);
            ov::SoPtr<ov::ITensor> remote_tensor{remote._ptr, std::move(owner)};
            return {std::make_shared<WeightSharingTensorView>(view,
                                                              m_shared_view_params,
                                                              std::move(remote_tensor),
                                                              std::move(params)),
                    nullptr};
        } catch (const std::exception& e) {
            // A refused import is not an error: fall back to HostTensorAllocation, as without weight sharing
            LOG_WARN("[NPUW] could not import a shared weight, falling back to a host tensor allocation: " << e.what());
            return HostTensorAllocation{}(ctx, meta);
        }
    }

private:
    // The import granularity of Level Zero (intel_npu::utils::STANDARD_PAGE_SIZE), see ov::intel_npu::import_size
    static constexpr std::size_t kStandardPageSize = 4096;
    ov::Tensor m_shared_view;
    ov::AnyMap m_shared_view_params;
};

}  // namespace weights
}  // namespace npuw
}  // namespace ov

namespace {
ov::weight_sharing::WeightBuffer lock_context_source(const ov::weight_sharing::Context& ctx,
                                                     ov::weight_sharing::DataID source_id) {
    for (const auto* sources : {&ctx.m_cache_sources, &ctx.m_runtime_sources}) {
        if (const auto it = sources->find(source_id); it != sources->end()) {
            if (auto buffer = it->second.m_weights.lock()) {
                return buffer;
            }
        }
    }
    return nullptr;
}

const ov::weight_sharing::WeightMetaData* find_context_meta(const ov::weight_sharing::Context& ctx,
                                                            ov::weight_sharing::DataID source_id,
                                                            ov::weight_sharing::DataID constant_id) {
    if (const auto metas = ctx.m_weight_registry.find(source_id); metas != ctx.m_weight_registry.end()) {
        if (const auto meta = metas->second.find(constant_id); meta != metas->second.end()) {
            return &meta->second;
        }
    }
    return nullptr;
}

// The constant is shared when the context registers it and it views exactly the registered region of its source.
// The source is taken from the constant itself, not from the context: the context holds its sources weakly and its
// entry may be a different instance viewing the same memory (each constant of a mapping has its own source buffer).
bool is_registered_in_context(const ov::op::v0::Constant& constant,
                              const ov::weight_sharing::Context& ctx,
                              ov::weight_sharing::DataID source_id,
                              ov::weight_sharing::DataID constant_id) {
    const auto meta = find_context_meta(ctx, source_id, constant_id);
    if (!meta || meta->m_size != constant.get_byte_size()) {
        return false;
    }
    const auto source = ov::weight_sharing::Extension::get_constant_source_buffer(constant);
    if (!source || meta->m_offset > source->size() || meta->m_size > source->size() - meta->m_offset) {
        return false;
    }
    return source->data_as<const char>() + meta->m_offset == static_cast<const char*>(constant.get_data_ptr());
}

// The device of a source in the context, and whether it is a runtime (or cache) source
std::optional<std::string> find_context_source_device(const ov::weight_sharing::Context& ctx,
                                                      ov::weight_sharing::DataID source_id,
                                                      bool& is_runtime_source) {
    if (const auto it = ctx.m_runtime_sources.find(source_id); it != ctx.m_runtime_sources.end()) {
        is_runtime_source = true;
        return it->second.m_device;
    }
    if (const auto it = ctx.m_cache_sources.find(source_id); it != ctx.m_cache_sources.end()) {
        is_runtime_source = false;
        return it->second.m_device;
    }
    return std::nullopt;
}
}  // namespace

namespace ov {
namespace npuw {
namespace weights {
namespace op {
Const::Const(const std::shared_ptr<ov::op::v0::Constant>& n,
             const std::shared_ptr<ov::weight_sharing::Context>& weight_sharing_ctx)
    : m_node(n) {
    m_cached_type = m_node->get_element_type();
    m_cached_shape = m_node->get_shape();
    m_cached_ptr = m_node->get_data_ptr();
    m_byte_size = m_node->get_byte_size();

    if (weight_sharing_ctx) {
        const auto source_id = ov::weight_sharing::Extension::get_constant_source_id(*m_node);
        const auto constant_id = ov::weight_sharing::Extension::get_constant_id(*m_node);
        if (source_id != ov::weight_sharing::invalid_source_id &&
            is_registered_in_context(*m_node, *weight_sharing_ctx, source_id, constant_id)) {
            m_weight_sharing_ctx = weight_sharing_ctx;
            m_source_id = source_id;
            m_constant_id = constant_id;
        }
    }

    std::optional<ov::weight_sharing::WeightOriginMetaData> origin_metadata =
        ov::weight_sharing::Extension::get_constant_origin(*m_node);
    if (origin_metadata) {
        m_has_weightless_cache_attr = true;
        m_offset = origin_metadata->m_offset;
    } else if (is_shared()) {
        // Not in the weights file: keep the shared source for export instead of a copy, serialize() writes the view
        m_source_for_export = ov::weight_sharing::Extension::get_constant_source_buffer(*m_node);
    } else {
        // See the comment in serialize() for more details
        LOG_WARN("Some pattern introduced a new Constant node not present in the original weights file. We need to "
                 "keep it in case export occurs. This will increase memory consumption.");
        m_copied_if_not_in_model = ov::npuw::util::copy_tensor_from_const(m_node);
    }
}

std::size_t Const::hash() const {
    std::size_t seed = std::hash<const void*>()(m_cached_ptr) + 0x9e3779b9;
    seed ^= m_cached_type.hash() + 0x9e3779b9;
    for (const auto& dim : m_cached_shape) {
        seed ^= std::hash<std::size_t>()(dim) + 0x9e3779b9;
    }
    return seed;
}

bool Const::operator==(const Const& other) const {
    return (m_cached_type == other.m_cached_type && m_cached_shape == other.m_cached_shape &&
            m_cached_ptr == other.m_cached_ptr);
}

void Const::validate_weight_range(std::size_t weights_size) const {
    // m_cached_type, m_cached_shape, m_offset and m_byte_size are read verbatim from the
    // (untrusted) blob - see serialize(). Check them before any pointer into the weights
    // storage is handed out or copied from.

    // element::string is rejected too: its "elements" are std::string objects, so a view over
    // the mmaped file would reinterpret raw file bytes as objects holding pointers.
    OPENVINO_ASSERT(m_cached_type.is_static() && m_cached_type != ov::element::string,
                    "[NPU] ORC weight has unsupported element type");
    // get_memory_size_safe() returns the *packed* size, matching both Constant::get_byte_size()
    // (the source of m_byte_size) and ITensor::get_byte_size() (the span of the view built from
    // it), hence correct for sub-byte types. Overflowing shape/byte size comes back as nullopt.
    const auto expected_byte_size = ov::util::get_memory_size_safe(m_cached_type, m_cached_shape);
    OPENVINO_ASSERT(expected_byte_size && *expected_byte_size == m_byte_size,
                    "[NPU] ORC weight byte_size does not match tensor shape");
    // Subtraction, not m_offset + m_byte_size: the sum can wrap. The first clause guards the
    // (unsigned) subtraction in the second.
    OPENVINO_ASSERT(m_offset <= weights_size && m_byte_size <= weights_size - m_offset,
                    "[NPU] ORC weight offset/size out of range");
}

bool Const::is_shared() const {
    return m_weight_sharing_ctx != nullptr;
}

ov::weight_sharing::WeightBuffer Const::get_shared_source() const {
    NPUW_ASSERT(is_shared());
    // Before detach() the constant holds its source; after it, the source kept for export or the context entry
    // (alive while any view of the source is alive)
    auto source =
        m_node ? ov::weight_sharing::Extension::get_constant_source_buffer(*m_node)
               : (m_source_for_export ? m_source_for_export : lock_context_source(*m_weight_sharing_ctx, m_source_id));
    NPUW_ASSERT(source && "The source of a shared weight has been released");
    return source;
}

ov::Tensor Const::shared_view() const {
    const auto meta = find_context_meta(*m_weight_sharing_ctx, m_source_id, m_constant_id);
    NPUW_ASSERT(meta && "A shared weight is not registered in its context anymore");
    const auto source = get_shared_source();
    NPUW_ASSERT(meta->m_offset <= source->size() && meta->m_size <= source->size() - meta->m_offset);
    // The view owns its source: it stays valid however long the bank or a host closure keeps it
    auto view =
        ov::make_tensor(m_cached_type, m_cached_shape, static_cast<void*>(source->data_as<char>() + meta->m_offset));
    return ov::make_tensor(ov::SoPtr<ov::ITensor>{view, source});
}

std::shared_ptr<ov::weight_sharing::Context> Const::get_weight_sharing_ctx() const {
    if (!is_shared()) {
        return nullptr;
    }
    const auto meta = find_context_meta(*m_weight_sharing_ctx, m_source_id, m_constant_id);
    NPUW_ASSERT(meta && "A shared weight is not registered in its context anymore");
    bool is_runtime_source = false;
    const auto device = find_context_source_device(*m_weight_sharing_ctx, m_source_id, is_runtime_source);
    NPUW_ASSERT(device.has_value() && "The source of a shared weight is not registered in its context anymore");
    auto constant_ctx = std::make_shared<ov::weight_sharing::Context>();
    constant_ctx->m_weight_registry[m_source_id].emplace(m_constant_id, *meta);
    // Keep the source in the same registry as in the context of the Const. The buffer is the one the views of this
    // Const own (get_shared_source()), so the entry merged into the bank context stays alive with them.
    const ov::weight_sharing::WeightSource source{*device, get_shared_source()};
    (is_runtime_source ? constant_ctx->m_runtime_sources : constant_ctx->m_cache_sources).emplace(m_source_id, source);
    return constant_ctx;
}

ov::Tensor Const::eval() const {
    if (is_shared()) {
        return shared_view();
    }

    if (m_node) {
        return ov::npuw::util::copy_tensor_from_const(m_node);
    }

    // Weightless import case. Mmmap CPU weight on demand to avoid allocating all weights at once.
    if (!m_weights_path.empty() || m_handle_provider) {
        NPUW_ASSERT(!m_read_from_bin &&
                    "Trying to read weight from weights file, but the weight has been already deserialized!");
        std::shared_ptr<ov::MappedMemory> mapped_memory;
        // Use handle_provider if available, otherwise use default mmap
        if (m_handle_provider) {
            mapped_memory = ov::npuw::s11n::mmap_weights(m_handle_provider);
        } else {
            mapped_memory = ov::load_mmap_object(ov::util::make_path(m_weights_path));
        }
        // Re-check: read_weight() saw the file as it was at import time, but it is mapped again
        // right above - possibly much later, and the file may have changed since.
        validate_weight_range(mapped_memory->size());
        m_mmaped_weights =
            std::make_shared<ov::npuw::s11n::Weights>(mapped_memory->data(), mapped_memory->size(), mapped_memory);
        return ov::Tensor(m_cached_type, m_cached_shape, m_mmaped_weights->data() + m_offset);
    }

    NPUW_ASSERT(m_read_from_bin && "Underlying data should have been read first! Or the tensor is already detached.");
    return m_read_from_bin;
}

LazyTensor::Meta Const::eval_meta() const {
    if (is_shared()) {
        // The device bank takes the shared weight itself instead of allocating a tensor and copying the weight
        const ov::AnyMap shared_view_params = {{shared_view_source_id_key, m_source_id},
                                               {shared_view_constant_id_key, m_constant_id}};
        return LazyTensor::Meta(m_cached_shape,
                                m_cached_type,
                                std::make_shared<RemoteTensorAllocation>(shared_view(), shared_view_params));
    }

    if (m_node) {
        return {m_node->get_shape(), m_node->get_element_type()};
    }

    // Weightless import case
    if (!m_weights_path.empty() || m_handle_provider) {
        return {m_cached_shape, m_cached_type};
    }

    NPUW_ASSERT(m_read_from_bin && "Underlying data should have been read first!");
    return {m_read_from_bin.get_shape(), m_read_from_bin.get_element_type()};
}

void Const::read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx) {
    NPUW_ASSERT(!m_node &&
                "LazyTensor can only read weight when it's being deserialized and not created from a Constant!");
    if (m_read_from_bin) {
        // already deserialized, see the comment in serialize() for more details
        return;
    }
    if (ctx.weights) {
        // The context maps the same file eval() maps lazily later on, so a malformed
        // weight description is rejected already at import time - for both branches below.
        validate_weight_range(ctx.weights->size());
        if (ctx.bf16_consts.find({m_offset, m_byte_size}) != ctx.bf16_consts.end()) {
            NPUW_ASSERT(m_cached_type == ov::element::f16);
            // Read original bf16 weight
            auto bf16_tensor = ov::Tensor(ov::element::bf16, m_cached_shape);
            NPUW_ASSERT(bf16_tensor.get_byte_size() == m_byte_size);
            std::memcpy(bf16_tensor.data(), ctx.weights->data() + m_offset, m_byte_size);

            m_read_from_bin = ov::Tensor(m_cached_type, m_cached_shape);
            NPUW_ASSERT(bf16_tensor.get_size() == m_read_from_bin.get_size());
            // Transform bf16 to f16 tensor
            using dst_type = typename element_type_traits<ov::element::Type_t::f16>::value_type;
            auto src_data = bf16_tensor.data<ov::bfloat16>();
            auto dst_data = m_read_from_bin.data<dst_type>();
            ov::reference::convert_from_bf16_to_f16_with_clamp(src_data, dst_data, m_read_from_bin.get_size());
        } else {
            // Each LazyTensor will mmap the whole weights file on demand (in eval()).
            // It doesn't introduce extra allocation, however it allows to gradually 1 by 1
            // read mmaped CPU weights and allocate them on device without loading all the weights first.
            // Thus the memory consumption during import is greatly reduced but at the slight cost of performance.
            NPUW_ASSERT(!ctx.weights_path.empty() || ctx.handle_provider);
            // Just save weights_path for the eval() to call the actual mmap.
            m_weights_path = ctx.weights_path;
            // Also save handle_provider if available
            m_handle_provider = ctx.handle_provider;
        }
    } else {
        auto it = ctx.consts_cache.find({m_offset, m_byte_size});
        NPUW_ASSERT(it != ctx.consts_cache.end() && "Couldn't find Constant in cache!");
        m_read_from_bin = ov::npuw::util::tensor_from_const(it->second);
        NPUW_ASSERT(m_read_from_bin.get_byte_size() == m_byte_size && m_read_from_bin.get_shape() == m_cached_shape &&
                    m_read_from_bin.get_element_type() == m_cached_type);
    }
}

// The weight has been copied to its destination and is not needed anymore: drop its file range from the page cache
// right away instead of leaving it there for the reclaim, so the weights do not pile up in the page cache during the
// model load. This has to happen after the mapping is released, pages that are still mapped cannot be dropped.
// TODO: Enabled only on Android for now, until a generic fix is found.
static void drop_file_range(const std::string& path,
                            const ov::FileHandleProvider& provider,
                            std::size_t offset,
                            std::size_t size) {
#if defined(__ANDROID__) && defined(POSIX_FADV_DONTNEED)
    if (size == 0 || (path.empty() && !provider) ||
        offset + size > static_cast<std::size_t>(std::numeric_limits<off_t>::max())) {
        return;
    }
    // The handle provider returns a new file descriptor on every call, the caller owns it
    const int fd = provider ? provider() : ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return;
    }
    // A provider may position the handle at the start of a weights region embedded in a larger
    // file (see ov::FileHandleProvider); `offset` is relative to that position, posix_fadvise is
    // not. Re-base it, and skip the hint rather than dropping the wrong range on overflow.
    const auto base = provider ? ov::util::get_file_position(fd).value_or(0u) : 0u;
    const auto max_off = static_cast<std::uint64_t>(std::numeric_limits<off_t>::max());
    if (base <= max_off - offset - size) {
        ::posix_fadvise(fd, static_cast<off_t>(base + offset), static_cast<off_t>(size), POSIX_FADV_DONTNEED);
    }
    ::close(fd);
#else
    static_cast<void>(path);
    static_cast<void>(provider);
    static_cast<void>(offset);
    static_cast<void>(size);
#endif
}

void Const::detach() {
    m_node.reset();
    m_read_from_bin = ov::Tensor();
    const bool was_mapped = m_mmaped_weights != nullptr;
    m_mmaped_weights.reset();
    if (was_mapped) {
        drop_file_range(m_weights_path, m_handle_provider, m_offset, m_byte_size);
    }
}

std::size_t Concat::hash() const {
    std::size_t seed = std::hash<std::size_t>()(axis) + 0x9e3779b9;
    for (auto& lt : tensors) {
        seed ^= lt.get_hash() + 0x9e3779b9;
    }
    return seed;
}

bool Concat::operator==(const Concat& other) const {
    return (axis == other.axis && tensors == other.tensors);
}

ov::Tensor Concat::eval() const {
    std::vector<ov::Tensor> to_concat;
    for (const auto& lt : tensors) {
        to_concat.push_back(lt.eval());
    }
    return ov::npuw::util::concat(to_concat, axis);
}

LazyTensor::Meta Concat::eval_meta() const {
    auto meta = tensors[0].eval_meta();
    ov::Shape shape = meta.shape;
    for (std::size_t i = 1; i < tensors.size(); ++i) {
        shape[axis] += tensors[i].eval_meta().shape[axis];
    }
    return {shape, meta.type};
}

void Concat::read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx) {
    for (auto& lt : tensors) {
        lt.read_weight(ctx);
    }
}

void Concat::detach() {
    for (auto&& lt : tensors) {
        lt.detach();
    }
}

std::size_t Unpack::hash() const {
    std::size_t seed = w.get_hash() + 0x9e3779b9;
    seed ^= z.get_hash() + 0x9e3779b9;
    seed ^= s.get_hash() + 0x9e3779b9;
    seed ^= type.hash() + 0x9e3779b9;
    for (const auto& dim : shape) {
        seed ^= std::hash<std::size_t>()(dim) + 0x9e3779b9;
    }
    return seed;
}

bool Unpack::operator==(const Unpack& other) const {
    return (type == other.type && shape == other.shape && w == other.w && z == other.z && s == other.s);
}

ov::Tensor Unpack::eval() const {
    const auto& gti = ov::get_tensor_impl;
    const auto& tw = w.eval();
    const auto& tz = z.eval();
    const auto& ts = s.eval();
    NPUW_ASSERT(tw);
    ov::Tensor dst(type, shape);
    if (tw && tz && ts) {
        ov::npuw::util::unpack(gti(tw), gti(tz), gti(ts), gti(dst));
    } else if (tw && ts) {
        ov::npuw::util::unpack(gti(tw), gti(ts), gti(dst));
    } else {
        NPUW_ASSERT(false && "Unsupported combination");
    }
    return dst;
}

LazyTensor::Meta Unpack::eval_meta() const {
    return {shape, type};
}

void Unpack::read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx) {
    w.read_weight(ctx);
    if (z) {  // could be empty
        z.read_weight(ctx);
    }
    s.read_weight(ctx);
}

void Unpack::detach() {
    w.detach();
    z.detach();
    s.detach();
}

std::size_t Permute::hash() const {
    std::size_t seed = tensor.get_hash() + 0x9e3779b9;
    for (const auto& axis : axes) {
        seed ^= std::hash<std::size_t>()(axis) + 0x9e3779b9;
    }
    return seed;
}

bool Permute::operator==(const Permute& other) const {
    return (axes == other.axes && tensor == other.tensor);
}

ov::Tensor Permute::eval() const {
    return ov::npuw::util::permute(tensor.eval(), axes);
}

LazyTensor::Meta Permute::eval_meta() const {
    auto meta = tensor.eval_meta();
    auto shape = meta.shape;
    ov::Shape new_shape;
    std::transform(axes.begin(), axes.end(), std::back_inserter(new_shape), [&](std::size_t i) {
        return shape[i];
    });
    return {new_shape, meta.type};
}

void Permute::read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx) {
    tensor.read_weight(ctx);
}

void Permute::detach() {
    tensor.detach();
}

std::size_t Convert::hash() const {
    std::size_t seed = type.hash() + 0x9e3779b9;
    seed ^= tensor.get_hash() + 0x9e3779b9;
    return seed;
}

bool Convert::operator==(const Convert& other) const {
    return (type == other.type && tensor == other.tensor);
}

ov::Tensor Convert::eval() const {
    NPUW_ASSERT(ov::element::f16 == type);
    return ov::npuw::util::to_f16(tensor.eval());
}

LazyTensor::Meta Convert::eval_meta() const {
    return {tensor.eval_meta().shape, type};
}

void Convert::read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx) {
    tensor.read_weight(ctx);
}

void Convert::detach() {
    tensor.detach();
}

std::size_t Subtract128::hash() const {
    return tensor.get_hash() ^ (ov::element::i8.hash() + 0x9e3779b9);
}

bool Subtract128::operator==(const Subtract128& other) const {
    return tensor == other.tensor;
}

ov::Tensor Subtract128::eval() const {
    const auto source = tensor.eval();
    OPENVINO_ASSERT(source.get_element_type() == ov::element::u8, "Subtract128 requires u8 input");
    ov::Tensor result(ov::element::i8, source.get_shape());
    const auto& get_tensor_impl = ov::get_tensor_impl;
    ov::npuw::util::subtract_128(get_tensor_impl(source), get_tensor_impl(result));
    return result;
}

LazyTensor::Meta Subtract128::eval_meta() const {
    const auto meta = tensor.eval_meta();
    OPENVINO_ASSERT(meta.type == ov::element::u8, "Subtract128 requires u8 input");
    return {meta.shape, ov::element::i8};
}

void Subtract128::read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx) {
    tensor.read_weight(ctx);
}

void Subtract128::detach() {
    tensor.detach();
}

std::size_t Gather::hash() const {
    std::size_t seed = w.get_hash() + 0x9e3779b9;
    seed ^= t.get_element_type().hash() + 0x9e3779b9;
    for (const auto& dim : t.get_shape()) {
        seed ^= std::hash<std::size_t>()(dim) + 0x9e3779b9;
    }
    auto ttype = t.get_element_type();
    NPUW_ASSERT(ttype == ov::element::f8e4m3 || ttype == ov::element::f8e5m2 || ttype == ov::element::f8e8m0);
    std::vector<uint8_t> t_data(t.get_size());
    std::memcpy(t_data.data(), static_cast<const uint8_t*>(t.data()), t.get_size());
    seed ^= t_data.size();
    for (const auto& el : t_data) {
        seed ^= std::hash<uint8_t>()(el) + 0x9e3779b9;
    }
    seed ^= dst_type.hash() + 0x9e3779b9;
    for (const auto& dim : dst_shape) {
        seed ^= std::hash<std::size_t>()(dim) + 0x9e3779b9;
    }
    return seed;
}

bool Gather::operator==(const Gather& other) const {
    auto ttype = t.get_element_type();
    NPUW_ASSERT(ttype == ov::element::f8e4m3 || ttype == ov::element::f8e5m2 || ttype == ov::element::f8e8m0);
    std::vector<uint8_t> t_data(t.get_size());
    std::memcpy(t_data.data(), static_cast<const uint8_t*>(t.data()), t.get_size());

    auto ttype_other = other.t.get_element_type();
    NPUW_ASSERT(ttype_other == ov::element::f8e4m3 || ttype_other == ov::element::f8e5m2 ||
                ttype_other == ov::element::f8e8m0);
    std::vector<uint8_t> t_other_data(other.t.get_size());
    std::memcpy(t_other_data.data(), static_cast<const uint8_t*>(other.t.data()), other.t.get_size());

    return (w == other.w && t.get_element_type() == other.t.get_element_type() &&
            t.get_shape() == other.t.get_shape() && t_data == t_other_data && dst_type == other.dst_type &&
            dst_shape == other.dst_shape);
}

ov::Tensor Gather::eval() const {
    auto ttype = t.get_element_type();
    NPUW_ASSERT(ttype == ov::element::f8e4m3 || ttype == ov::element::f8e5m2 || ttype == ov::element::f8e8m0);
    ov::Tensor dst(dst_type, dst_shape);
    const auto& gti = ov::get_tensor_impl;
    ov::npuw::util::gather_cb4(gti(t), gti(w.eval()), gti(dst));
    return dst;
}

LazyTensor::Meta Gather::eval_meta() const {
    return {dst_shape, dst_type};
}

void Gather::read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx) {
    w.read_weight(ctx);
}

void Gather::detach() {
    w.detach();
}

}  // namespace op

// Stable, permanently assigned op-type IDs.
// Once assigned, IDs are NEVER changed and NEVER reused, even if an op is retired.
// Retired IDs must be kept as comments to prevent accidental recycling.
enum class TransformType : std::uint16_t {
    CONST = 1,
    CONCAT = 2,
    UNPACK = 3,
    PERMUTE = 4,
    CONVERT = 5,
    GATHER = 6,
    SUBTRACT_128 = 7,
};

struct LazyTensorImpl {
    LazyTensorImpl() = default;
    explicit LazyTensorImpl(LazyTensor::Transform&& t);
    bool operator==(const LazyTensorImpl& other) const;

    ov::Tensor eval() const;
    LazyTensor::Meta eval_meta() const;
    std::size_t get_hash() const;
    void get_transformations(std::vector<LazyTensor::Transform>& vec) const;

    void detach();

    void read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx);
    void serialize(ov::npuw::orc::Stream& stream);

    LazyTensor::Transform m_transform;
    std::size_t m_hash = 0;
};

}  // namespace weights
}  // namespace npuw
}  // namespace ov

using namespace ov::npuw::weights::op;
using ov::npuw::weights::LazyTensorImpl;

// std::visit helper
template <class... Ts>
struct overloaded : Ts... {
    using Ts::operator()...;
};
template <class... Ts>
overloaded(Ts...) -> overloaded<Ts...>;

namespace {

ov::npuw::weights::TransformType get_transform_type(const ov::npuw::weights::op::Const&) {
    return ov::npuw::weights::TransformType::CONST;
}

ov::npuw::weights::TransformType get_transform_type(const ov::npuw::weights::op::Concat&) {
    return ov::npuw::weights::TransformType::CONCAT;
}

ov::npuw::weights::TransformType get_transform_type(const ov::npuw::weights::op::Unpack&) {
    return ov::npuw::weights::TransformType::UNPACK;
}

ov::npuw::weights::TransformType get_transform_type(const ov::npuw::weights::op::Permute&) {
    return ov::npuw::weights::TransformType::PERMUTE;
}

ov::npuw::weights::TransformType get_transform_type(const ov::npuw::weights::op::Convert&) {
    return ov::npuw::weights::TransformType::CONVERT;
}

ov::npuw::weights::TransformType get_transform_type(const ov::npuw::weights::op::Gather&) {
    return ov::npuw::weights::TransformType::GATHER;
}

ov::npuw::weights::TransformType get_transform_type(const ov::npuw::weights::op::Subtract128&) {
    return ov::npuw::weights::TransformType::SUBTRACT_128;
}

}  // namespace

namespace ov {
namespace npuw {
namespace weights {
namespace op {

void Const::serialize(ov::npuw::orc::Stream& stream) {
    std::string type_str;
    if (stream.output()) {
        type_str = m_cached_type.to_string();
    }
    stream & type_str & m_cached_shape & m_offset & m_byte_size;
    if (stream.input()) {
        m_cached_type = ov::element::Type(type_str);
    }

    ov::Tensor weight_to_write;
    if (stream.output()) {
        weight_to_write = m_copied_if_not_in_model;
        if (!weight_to_write && is_shared() && !m_has_weightless_cache_attr) {
            // A shared constant not present in the weights file keeps no copy (see the constructor): write the view
            weight_to_write = shared_view();
        }
    }
    bool contains_weight = static_cast<bool>(weight_to_write);
    stream & contains_weight;
    if (contains_weight) {
        if (stream.output()) {
            stream & weight_to_write;
            m_copied_if_not_in_model = ov::Tensor();
        } else {
            stream & m_read_from_bin;
        }
    }
}

void Concat::serialize(ov::npuw::orc::Stream& stream) {
    stream & axis & tensors;
}

void Unpack::serialize(ov::npuw::orc::Stream& stream) {
    std::string type_str;
    if (stream.output()) {
        type_str = type.to_string();
    }
    stream & type_str & shape & w & z & s;
    if (stream.input()) {
        type = ov::element::Type(type_str);
    }
}

void Permute::serialize(ov::npuw::orc::Stream& stream) {
    stream & axes & tensor;
}

void Convert::serialize(ov::npuw::orc::Stream& stream) {
    std::string type_str;
    if (stream.output()) {
        type_str = type.to_string();
    }
    stream & type_str & tensor;
    if (stream.input()) {
        type = ov::element::Type(type_str);
    }
}

void Subtract128::serialize(ov::npuw::orc::Stream& stream) {
    stream & tensor;
}

void Gather::serialize(ov::npuw::orc::Stream& stream) {
    std::string type_str;
    if (stream.output()) {
        type_str = dst_type.to_string();
    }
    stream & type_str & dst_shape & w & t;
    if (stream.input()) {
        dst_type = ov::element::Type(type_str);
    }
}

}  // namespace op

void LazyTensorImpl::serialize(ov::npuw::orc::Stream& stream) {
    stream & m_hash;

    if (stream.output()) {
        std::visit(
            [&](auto& op) {
                const auto type_id = static_cast<ov::npuw::orc::TypeId>(get_transform_type(op));
                auto section = ov::npuw::orc::make_payload_section(type_id, op.kVersion, op);
                ov::npuw::orc::serialize(stream, section);
            },
            m_transform);
        return;
    }

    ov::npuw::orc::Section section;
    ov::npuw::orc::serialize(stream, section);
    switch (static_cast<TransformType>(section.type)) {
    case TransformType::CONCAT:
        m_transform.emplace<op::Concat>(ov::npuw::orc::load_versioned_payload<op::Concat>(section));
        break;
    case TransformType::CONST:
        m_transform.emplace<op::Const>(ov::npuw::orc::load_versioned_payload<op::Const>(section));
        break;
    case TransformType::CONVERT:
        m_transform.emplace<op::Convert>(ov::npuw::orc::load_versioned_payload<op::Convert>(section));
        break;
    case TransformType::PERMUTE:
        m_transform.emplace<op::Permute>(ov::npuw::orc::load_versioned_payload<op::Permute>(section));
        break;
    case TransformType::UNPACK:
        m_transform.emplace<op::Unpack>(ov::npuw::orc::load_versioned_payload<op::Unpack>(section));
        break;
    case TransformType::GATHER:
        m_transform.emplace<op::Gather>(ov::npuw::orc::load_versioned_payload<op::Gather>(section));
        break;
    case TransformType::SUBTRACT_128:
        m_transform.emplace<op::Subtract128>(ov::npuw::orc::load_versioned_payload<op::Subtract128>(section));
        break;
    default:
        OPENVINO_THROW("ORC LazyTensor: unknown op_type ", section.type, " — please upgrade NPUW");
        break;
    }
}

void LazyTensor::serialize(ov::npuw::orc::Stream& stream) {
    bool is_initialized = static_cast<bool>(m_impl);
    stream & is_initialized;
    if (!is_initialized) {
        if (stream.input()) {
            m_impl.reset();
        }
        return;
    }

    if (stream.output()) {
        m_impl->serialize(stream);
    } else {
        m_impl = std::make_shared<LazyTensorImpl>();
        m_impl->serialize(stream);
    }
}

}  // namespace weights

namespace orc {
void serialize(ov::npuw::orc::Stream& stream, ov::npuw::weights::LazyTensor& var) {
    var.serialize(stream);
}
}  // namespace orc

}  // namespace npuw
}  // namespace ov

LazyTensorImpl::LazyTensorImpl(LazyTensor::Transform&& t)
    : m_transform(std::move(t)),
      m_hash(std::visit(overloaded{[](const auto& op) {
                            return op.hash();
                        }},
                        m_transform)) {}

bool LazyTensorImpl::operator==(const LazyTensorImpl& other) const {
    return m_hash == other.m_hash && m_transform == other.m_transform;
}

ov::Tensor LazyTensorImpl::eval() const {
    /* FIXME:
    Consider case:
        model1: concat->permute->f16
        model2: permute->f16
    Due to different history of transformation new tensors will be allocated for model2.
    However, we could avoid it by introducing a proper slicing on top of known axes and
    some kind of indicator that the only difference is concat and we should look for an existing ov::Tensor.
    Perhaps it should be done after model compilation and not handled here.
    */
    return std::visit(overloaded{[](const auto& op) {
                          return op.eval();
                      }},
                      m_transform);
}

LazyTensor::Meta LazyTensorImpl::eval_meta() const {
    return std::visit(overloaded{[](const auto& op) {
                          return op.eval_meta();
                      }},
                      m_transform);
}

void LazyTensorImpl::read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx) {
    std::visit(overloaded{[&ctx](auto& op) {
                   return op.read_weight(ctx);
               }},
               m_transform);
}

std::size_t LazyTensorImpl::get_hash() const {
    return m_hash;
}

void LazyTensorImpl::get_transformations(std::vector<LazyTensor::Transform>& vec) const {
    vec.push_back(m_transform);
    std::visit(overloaded{
                   [&vec](const op::Concat& op) {
                       for (const auto& lt : op.tensors) {
                           auto next_tr = lt.get_transformations();
                           vec.insert(vec.end(), next_tr.begin(), next_tr.end());
                       }
                   },
                   [](const op::Const& op) {
                       // do nothing
                   },
                   [&vec](const op::Convert& op) {
                       auto next_tr = op.tensor.get_transformations();
                       vec.insert(vec.end(), next_tr.begin(), next_tr.end());
                   },
                   [&vec](const op::Subtract128& op) {
                       auto next_tr = op.tensor.get_transformations();
                       vec.insert(vec.end(), next_tr.begin(), next_tr.end());
                   },
                   [&vec](const op::Permute& op) {
                       auto next_tr = op.tensor.get_transformations();
                       vec.insert(vec.end(), next_tr.begin(), next_tr.end());
                   },
                   [&vec](const op::Unpack& op) {
                       auto next_w_tr = op.w.get_transformations();
                       vec.insert(vec.end(), next_w_tr.begin(), next_w_tr.end());
                       auto next_z_tr = op.z.get_transformations();
                       vec.insert(vec.end(), next_z_tr.begin(), next_z_tr.end());
                       auto next_s_tr = op.s.get_transformations();
                       vec.insert(vec.end(), next_s_tr.begin(), next_s_tr.end());
                   },
                   [&vec](const op::Gather& op) {
                       auto next_tr = op.w.get_transformations();
                       vec.insert(vec.end(), next_tr.begin(), next_tr.end());
                   },
               },
               m_transform);
}

void LazyTensorImpl::detach() {
    std::visit(overloaded{[](auto& op) {
                   op.detach();
               }},
               m_transform);
}

LazyTensor::LazyTensor(const std::shared_ptr<ov::op::v0::Constant>& const_ptr,
                       const std::shared_ptr<ov::weight_sharing::Context>& weight_sharing_ctx)
    : m_impl(std::make_shared<LazyTensorImpl>(op::Const(const_ptr, weight_sharing_ctx))) {}
LazyTensor::LazyTensor(const std::vector<LazyTensor>& to_concat, const std::size_t axis)
    : m_impl(std::make_shared<LazyTensorImpl>(op::Concat(to_concat, axis))) {}
LazyTensor::LazyTensor(const LazyTensor& cw,
                       const LazyTensor& cz,
                       const LazyTensor& cs,
                       const ov::element::Type& type,
                       const ov::Shape& shape)
    : m_impl(std::make_shared<LazyTensorImpl>(op::Unpack(cw, cz, cs, type, shape))) {}
LazyTensor::LazyTensor(const LazyTensor& cw,
                       const ov::Tensor& t,
                       const ov::element::Type& dst_type,
                       const ov::Shape& dst_shape)
    : m_impl(std::make_shared<LazyTensorImpl>(op::Gather(cw, t, dst_type, dst_shape))) {}

LazyTensor LazyTensor::permute(const std::vector<std::size_t>& axes) {
    LazyTensor new_lt;
    new_lt.m_impl = std::make_shared<LazyTensorImpl>(op::Permute(*this, axes));
    return new_lt;
}

LazyTensor LazyTensor::convert(const ov::element::Type& type) {
    LazyTensor new_lt;
    new_lt.m_impl = std::make_shared<LazyTensorImpl>(op::Convert(*this, type));
    return new_lt;
}

LazyTensor LazyTensor::subtract_128() {
    LazyTensor new_lt;
    new_lt.m_impl = std::make_shared<LazyTensorImpl>(op::Subtract128(*this));
    return new_lt;
}

bool LazyTensor::operator==(const LazyTensor& other) const {
    if (!m_impl && !other.m_impl) {
        return true;
    }
    if ((!m_impl && other.m_impl) || (m_impl && !other.m_impl)) {
        return false;
    }
    return *m_impl.get() == *other.m_impl.get();
}

bool LazyTensor::operator!=(const LazyTensor& other) const {
    return !(*this == other);
}

ov::Tensor LazyTensor::eval() const {
    if (!m_impl) {
        return ov::Tensor();
    }
    return m_impl->eval();
}

LazyTensor::Meta::Meta(ov::Shape shape,
                       ov::element::Type type,
                       std::shared_ptr<MetaTensorAllocationStrategy> tensor_alloc_strategy)
    : shape(std::move(shape)),
      type(type),
      tensor_allocation_strategy(std::move(tensor_alloc_strategy)) {
    NPUW_ASSERT(tensor_allocation_strategy && "LazyTensor::Meta requires a tensor allocation strategy");
}

ov::SoPtr<ov::ITensor> LazyTensor::Meta::createTensor(ov::SoPtr<ov::IRemoteContext> ctx) const {
    return (*tensor_allocation_strategy)(std::move(ctx), *this);
}

std::shared_ptr<LazyTensor::MetaTensorAllocationStrategy> LazyTensor::Meta::getDefaultTensorAllocationStrategy() {
    // Stateless: one instance serves every Meta
    static const auto host_tensor_allocation = std::make_shared<HostTensorAllocation>();
    return host_tensor_allocation;
}

LazyTensor::Meta LazyTensor::eval_meta() const {
    if (!m_impl) {
        return {};
    }
    return m_impl->eval_meta();
}

void LazyTensor::read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx) {
    NPUW_ASSERT(m_impl && "Trying to read weights into uninitialized tensor!");
    m_impl->read_weight(ctx);
}

LazyTensor::operator bool() const {
    return m_impl != nullptr;
}

std::size_t LazyTensor::get_hash() const {
    if (!m_impl) {
        return 0;
    }
    return m_impl->get_hash();
}

std::vector<LazyTensor::Transform> LazyTensor::get_transformations() const {
    if (!m_impl) {
        return {};
    }

    std::vector<LazyTensor::Transform> transformations;
    m_impl->get_transformations(transformations);
    return transformations;
}

void LazyTensor::detach() {
    if (m_impl) {
        m_impl->detach();
    }
}

std::shared_ptr<ov::weight_sharing::Context> LazyTensor::get_weight_sharing_ctx() const {
    if (!m_impl) {
        return nullptr;
    }
    // Only a LazyTensor which *is* a shared Const answers: a transformation of shared Consts is a new tensor
    if (const auto* constant = std::get_if<op::Const>(&m_impl->m_transform)) {
        return constant->get_weight_sharing_ctx();
    }
    return nullptr;
}

std::size_t LazyTensor::Hash::operator()(const LazyTensor& lt) const {
    return lt.get_hash();
}
