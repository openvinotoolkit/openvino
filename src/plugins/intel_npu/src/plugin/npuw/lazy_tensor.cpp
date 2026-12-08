// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "lazy_tensor.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <variant>

#ifdef __ANDROID__
#    include <fcntl.h>
#    include <unistd.h>
#endif

#include "intel_npu/utils/stable_tensor_view.hpp"
#include "logging.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/reference/convert.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/file_util.hpp"
#include "openvino/util/mmap_object.hpp"
#include "orc.hpp"
#include "util.hpp"

using ov::npuw::weights::LazyTensor;

namespace ov {
namespace npuw {
namespace weights {
namespace op {
Const::Const(const std::shared_ptr<ov::op::v0::Constant>& n) : m_node(n) {
    m_cached_type = m_node->get_element_type();
    m_cached_shape = m_node->get_shape();
    m_cached_ptr = m_node->get_data_ptr();
    m_byte_size = m_node->get_byte_size();

    auto rt_info = m_node->get_rt_info();
    auto weightless_cache_attr = rt_info.find(ov::WeightlessCacheAttribute::get_type_info_static());
    if (weightless_cache_attr != rt_info.end()) {
        const auto& attr = weightless_cache_attr->second.as<ov::WeightlessCacheAttribute>();
        m_offset = attr.bin_offset;
        m_original_type = attr.original_dtype;
        m_has_offset = true;
    } else {
        // See the comment in serialize() for more details
        LOG_WARN("Some pattern introduced a new Constant node not present in the original weights file. We need to "
                 "keep it in case export occurs. This will increase memory consumption.");
        m_copied_if_not_in_model = ov::npuw::util::copy_tensor_from_const(m_node);
    }
}

std::size_t Const::hash() const {
    std::size_t seed = m_embedded_fingerprint ? *m_embedded_fingerprint
                                              : (m_canonical_offset ? std::hash<std::size_t>()(m_offset)
                                                                    : std::hash<const void*>()(m_cached_ptr));
    seed += 0x9e3779b9;
    if (m_canonical_offset) {
        seed ^= std::hash<std::size_t>()(m_byte_size) + 0x9e3779b9;
    }
    seed ^= m_cached_type.hash() + 0x9e3779b9;
    for (const auto& dim : m_cached_shape) {
        seed ^= std::hash<std::size_t>()(dim) + 0x9e3779b9;
    }
    return seed;
}

bool Const::operator==(const Const& other) const {
    if (m_cached_type != other.m_cached_type || m_cached_shape != other.m_cached_shape ||
        m_canonical_offset != other.m_canonical_offset) {
        return false;
    }
    if (m_embedded_fingerprint || other.m_embedded_fingerprint) {
        return m_embedded_fingerprint && other.m_embedded_fingerprint &&
               *m_embedded_fingerprint == *other.m_embedded_fingerprint;
    }
    if (m_canonical_offset) {
        return m_offset == other.m_offset && m_byte_size == other.m_byte_size;
    }
    if (m_cached_ptr != other.m_cached_ptr) {
        return false;
    }
    return m_cached_ptr != nullptr ||
           (m_offset == other.m_offset && m_byte_size == other.m_byte_size && m_weights_path == other.m_weights_path);
}

bool Const::mark_canonical_offset() {
    if (!m_has_offset) {
        return false;
    }
    m_canonical_offset = true;
    return true;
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

static void drop_file_range(const std::string& path,
                            const ov::FileHandleProvider& provider,
                            std::size_t offset,
                            std::size_t size);

struct MappedWeightLifetime {
    MappedWeightLifetime(ov::npuw::s11n::WeightsPtr mapped_weights,
                         std::string weights_path,
                         ov::FileHandleProvider handle_provider,
                         std::size_t weight_offset,
                         std::size_t weight_size)
        : weights(std::move(mapped_weights)),
          path(std::move(weights_path)),
          provider(std::move(handle_provider)),
          offset(weight_offset),
          size(weight_size) {}

    ov::npuw::s11n::WeightsPtr weights;
    std::string path;
    ov::FileHandleProvider provider;
    std::size_t offset;
    std::size_t size;

    ~MappedWeightLifetime() {
        weights.reset();
        try {
            drop_file_range(path, provider, offset, size);
        } catch (const std::exception& ex) {
            LOG_WARN("Failed to release mapped weight range: " << ex.what());
        }
    }
};

ov::Tensor Const::eval() const {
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
        auto weights =
            std::make_shared<ov::npuw::s11n::Weights>(mapped_memory->data(), mapped_memory->size(), mapped_memory);
        auto lifetime =
            std::make_shared<MappedWeightLifetime>(weights, m_weights_path, m_handle_provider, m_offset, m_byte_size);
        auto* data = weights->data();
        auto view = ov::make_tensor(m_cached_type, m_cached_shape, data ? data + m_offset : nullptr);
        return ov::make_tensor(ov::SoPtr<ov::ITensor>(view, lifetime));
    }

    NPUW_ASSERT(m_read_from_bin && "Underlying data should have been read first! Or the tensor is already detached.");
    return m_read_from_bin;
}

LazyTensor::Meta Const::eval_meta() const {
    // Metadata remains available after detach so reshape views can be bound to allocated owners.
    return {m_cached_shape, m_cached_type};
}

void Const::read_weight(const ov::npuw::s11n::WeightsContext& ctx) {
    NPUW_ASSERT(!m_node &&
                "LazyTensor can only read weight when it's being deserialized and not created from a Constant!");
    if (m_read_from_bin) {
        // already deserialized, see the comment in serialize() for more details
        return;
    }
    const bool legacy_bf16 = !m_original_type.is_static() && m_cached_type == ov::element::f16 &&
                             ctx.bf16_consts.find({m_offset, m_byte_size}) != ctx.bf16_consts.end();
    OPENVINO_ASSERT(!legacy_bf16,
                    "Legacy weightless f16 Const does not record its original type; use a full cache or re-export");
    if (ctx.weights) {
        // ctx.weights maps the very same file eval() maps lazily later on, so a malformed
        // weight description is rejected already at import time - for both branches below.
        validate_weight_range(ctx.weights->size());
        const bool convert_bf16 = m_original_type == ov::element::bf16 && m_cached_type == ov::element::f16;
        OPENVINO_ASSERT(!m_original_type.is_static() || m_original_type == m_cached_type || convert_bf16,
                        "Unsupported original weight type conversion in cache");
        if (!m_original_type.is_static()) {
            m_original_type = convert_bf16 ? ov::element::bf16 : m_cached_type;
        }
        if (convert_bf16) {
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
        const auto constant = ctx.find_constant(m_offset,
                                                m_byte_size,
                                                m_cached_type,
                                                m_original_type.is_static() ? &m_original_type : nullptr);
        if (!m_original_type.is_static()) {
            const auto& rt_info = constant->get_rt_info();
            const auto attr = rt_info.find(ov::WeightlessCacheAttribute::get_type_info_static());
            OPENVINO_ASSERT(attr != rt_info.end(), "Weightless Constant has no original type metadata");
            m_original_type = attr->second.as<ov::WeightlessCacheAttribute>().original_dtype;
        }
        m_read_from_bin = ov::npuw::util::tensor_from_const(constant);
        const auto expected_size = ov::util::get_memory_size_safe(m_cached_type, m_cached_shape);
        NPUW_ASSERT(m_cached_type.is_static() && m_cached_type != ov::element::string && expected_size &&
                    *expected_size == m_byte_size && m_read_from_bin.get_byte_size() == m_byte_size);
        auto view = ov::make_tensor(m_cached_type, m_cached_shape, m_read_from_bin.data());
        m_read_from_bin = ov::make_tensor(ov::SoPtr<ov::ITensor>(view, constant));
    }
}

// Request dropping the file range after releasing this Const's mapping. An outstanding view can keep it mapped longer.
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

void Concat::read_weight(const ov::npuw::s11n::WeightsContext& ctx) {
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

void Unpack::read_weight(const ov::npuw::s11n::WeightsContext& ctx) {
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

void Permute::read_weight(const ov::npuw::s11n::WeightsContext& ctx) {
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

void Convert::read_weight(const ov::npuw::s11n::WeightsContext& ctx) {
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

void Subtract128::read_weight(const ov::npuw::s11n::WeightsContext& ctx) {
    tensor.read_weight(ctx);
}

void Subtract128::detach() {
    tensor.detach();
}

Reshape::Reshape(const LazyTensor& source, ov::Shape target_shape, bool canonical)
    : tensor(source),
      shape(std::move(target_shape)),
      canonical_offset(canonical) {
    OPENVINO_ASSERT(tensor, "Cannot reshape an uninitialized LazyTensor");
    eval_meta();
}

std::size_t Reshape::hash() const {
    auto seed = tensor.get_hash() + 0x9e3779b9;
    for (const auto dim : shape) {
        seed ^= std::hash<std::size_t>()(dim) + 0x9e3779b9;
    }
    return seed;
}

bool Reshape::operator==(const Reshape& other) const {
    return shape == other.shape && canonical_offset == other.canonical_offset && tensor == other.tensor;
}

ov::Tensor Reshape::eval() const {
    const auto meta = eval_meta();
    const auto source = tensor.eval();
    OPENVINO_ASSERT(source.is_continuous(), "LazyTensor reshape requires contiguous input");
    const auto owner = ov::get_tensor_impl(source);
    auto view = std::make_shared<intel_npu::StableTensorView>(owner, meta.shape);
    return ov::make_tensor(ov::SoPtr<ov::ITensor>(view, owner._so));
}

LazyTensor::Meta Reshape::eval_meta() const {
    const auto meta = tensor.eval_meta();
    OPENVINO_ASSERT(
        ov::util::get_memory_size_safe(meta.type, meta.shape) && ov::util::get_memory_size_safe(meta.type, shape),
        "LazyTensor reshape shape overflows");
    OPENVINO_ASSERT(ov::shape_size(meta.shape) == ov::shape_size(shape),
                    "LazyTensor reshape must preserve the element count");
    return {shape, meta.type};
}

void Reshape::read_weight(const ov::npuw::s11n::WeightsContext& ctx) {
    tensor.read_weight(ctx);
}

void Reshape::detach() {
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

void Gather::read_weight(const ov::npuw::s11n::WeightsContext& ctx) {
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
    RESHAPE = 8,
};

struct LazyTensorImpl {
    LazyTensorImpl() = default;
    explicit LazyTensorImpl(LazyTensor::Transform&& t);
    bool operator==(const LazyTensorImpl& other) const;

    ov::Tensor eval() const;
    LazyTensor::Meta eval_meta() const;
    std::size_t get_hash() const;
    const void* const_data_ptr() const;
    ov::Tensor imported_const_for_comparison() const;
    bool has_embedded_source() const;
    bool has_same_sources(const LazyTensorImpl& other) const;
    LazyTensor reshape_source() const;
    LazyTensor canonicalize_constant_shape() const;
    LazyTensor prepare_weight_source_types() const;
    void get_transformations(std::vector<LazyTensor::Transform>& vec) const;

    void detach();

    void read_weight(const ov::npuw::s11n::WeightsContext& ctx);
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

ov::npuw::weights::TransformType get_transform_type(const ov::npuw::weights::op::Reshape&) {
    return ov::npuw::weights::TransformType::RESHAPE;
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

    bool contains_weight = static_cast<bool>(m_copied_if_not_in_model);
    stream & contains_weight;
    if (stream.input()) {
        m_has_offset = !contains_weight;
    }
    if (contains_weight) {
        if (stream.output()) {
            // Multiple reshape closures can serialize the same source.
            stream & m_copied_if_not_in_model;
        } else {
            OPENVINO_ASSERT(m_cached_type.is_static() && m_cached_type != ov::element::string,
                            "[NPU] ORC embedded weight has unsupported element type");
            const auto expected_byte_size = ov::util::get_memory_size_safe(m_cached_type, m_cached_shape);
            OPENVINO_ASSERT(expected_byte_size && *expected_byte_size == m_byte_size,
                            "[NPU] ORC embedded weight byte size does not match its type and shape");
            stream & m_read_from_bin;
            OPENVINO_ASSERT(m_read_from_bin, "[NPU] ORC embedded weight is not initialized");
            OPENVINO_ASSERT(m_read_from_bin.get_element_type() == m_cached_type,
                            "[NPU] ORC embedded weight type does not match its metadata");
            OPENVINO_ASSERT(m_read_from_bin.get_shape() == m_cached_shape,
                            "[NPU] ORC embedded weight shape does not match its metadata");
            OPENVINO_ASSERT(m_read_from_bin.get_byte_size() == m_byte_size,
                            "[NPU] ORC embedded weight byte size does not match its metadata");
            const auto bytes = m_byte_size == 0
                                   ? std::string_view{}
                                   : std::string_view(static_cast<const char*>(m_read_from_bin.data()), m_byte_size);
            m_embedded_fingerprint = std::hash<std::string_view>{}(bytes);
        }
    }
    if ((m_canonical_offset || m_record_original_type) && (stream.input() || m_original_type.is_static())) {
        std::string original_type;
        if (stream.output()) {
            OPENVINO_ASSERT(m_original_type.is_static(), "Canonical weight has no original element type");
            original_type = m_original_type.to_string();
        }
        stream & original_type;
        if (stream.input()) {
            m_original_type = ov::element::Type(original_type);
            OPENVINO_ASSERT(m_has_offset && m_original_type.is_static(),
                            "Malformed weight source original element type");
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

void Reshape::serialize(ov::npuw::orc::Stream& stream) {
    stream & tensor & shape & canonical_offset;
    if (stream.input()) {
        OPENVINO_ASSERT(tensor, "Malformed LazyTensor Reshape source");
        if (canonical_offset) {
            OPENVINO_ASSERT(tensor.mark_canonical_offset(), "Malformed LazyTensor Reshape canonical source");
        }
        eval_meta();
    }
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
                auto version = op.kVersion;
                if constexpr (std::is_same_v<std::decay_t<decltype(op)>, ov::npuw::weights::op::Const>) {
                    if (op.m_canonical_offset && op.m_original_type.is_static()) {
                        version = op.kCanonicalVersion;
                    } else if (op.m_record_original_type && op.m_original_type.is_static()) {
                        version = op.kSourceTypeVersion;
                    }
                }
                auto section = ov::npuw::orc::make_payload_section(type_id, version, op);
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
        if (section.version == op::Const::kCanonicalVersion || section.version == op::Const::kSourceTypeVersion) {
            OPENVINO_ASSERT(!section.is_container(), "Typed Const section must be a leaf");
            op::Const constant;
            constant.m_canonical_offset = section.version == op::Const::kCanonicalVersion;
            constant.m_record_original_type = section.version == op::Const::kSourceTypeVersion;
            auto reader = ov::npuw::orc::Stream::memory_reader(section.payload.data(), section.payload.size());
            constant.serialize(reader);
            OPENVINO_ASSERT(reader.remaining() == 0u, "Typed Const payload has trailing bytes");
            m_transform.emplace<op::Const>(std::move(constant));
        } else {
            m_transform.emplace<op::Const>(ov::npuw::orc::load_versioned_payload<op::Const>(section));
        }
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
    case TransformType::RESHAPE:
        m_transform.emplace<op::Reshape>(ov::npuw::orc::load_versioned_payload<op::Reshape>(section));
        break;
    default:
        OPENVINO_THROW("ORC LazyTensor: unknown op_type ", section.type, " — please upgrade NPUW");
        break;
    }
    if (has_embedded_source()) {
        m_hash = std::visit(
            [](const auto& op) {
                return op.hash();
            },
            m_transform);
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

void LazyTensorImpl::read_weight(const ov::npuw::s11n::WeightsContext& ctx) {
    std::visit(overloaded{[&ctx](auto& op) {
                   return op.read_weight(ctx);
               }},
               m_transform);
}

std::size_t LazyTensorImpl::get_hash() const {
    return m_hash;
}

const void* LazyTensorImpl::const_data_ptr() const {
    const auto* c = std::get_if<op::Const>(&m_transform);
    if (c == nullptr || c->m_node == nullptr) {
        return nullptr;
    }
    return c->m_cached_ptr;
}

ov::Tensor LazyTensorImpl::imported_const_for_comparison() const {
    const auto* c = std::get_if<op::Const>(&m_transform);
    if (c == nullptr || c->m_node || (!c->m_read_from_bin && c->m_weights_path.empty() && !c->m_handle_provider)) {
        return {};
    }
    return c->eval();
}

bool LazyTensorImpl::has_embedded_source() const {
    std::vector<LazyTensor::Transform> transformations;
    get_transformations(transformations);
    return std::any_of(transformations.begin(), transformations.end(), [](const auto& transform) {
        const auto* constant = std::get_if<op::Const>(&transform);
        return constant && constant->m_embedded_fingerprint.has_value();
    });
}

bool LazyTensorImpl::has_same_sources(const LazyTensorImpl& other) const {
    if (this == &other) {
        return true;
    }
    auto same_child = [](const LazyTensor& left, const LazyTensor& right) {
        if (left.m_impl == right.m_impl) {
            return true;
        }
        return left.m_impl && right.m_impl && left.m_impl->has_same_sources(*right.m_impl);
    };
    return std::visit(
        [&](const auto& op) {
            using Op = std::decay_t<decltype(op)>;
            const auto* rhs = std::get_if<Op>(&other.m_transform);
            if (!rhs) {
                return false;
            }
            if constexpr (std::is_same_v<Op, ov::npuw::weights::op::Const>) {
                return false;
            } else if constexpr (std::is_same_v<Op, ov::npuw::weights::op::Concat>) {
                if (op.tensors.size() != rhs->tensors.size()) {
                    return false;
                }
                for (std::size_t i = 0; i < op.tensors.size(); ++i) {
                    if (!same_child(op.tensors[i], rhs->tensors[i])) {
                        return false;
                    }
                }
                return true;
            } else if constexpr (std::is_same_v<Op, ov::npuw::weights::op::Unpack>) {
                return same_child(op.w, rhs->w) && same_child(op.z, rhs->z) && same_child(op.s, rhs->s);
            } else if constexpr (std::is_same_v<Op, ov::npuw::weights::op::Gather>) {
                return same_child(op.w, rhs->w);
            } else {
                return same_child(op.tensor, rhs->tensor);
            }
        },
        m_transform);
}

LazyTensor LazyTensorImpl::reshape_source() const {
    const auto* reshape = std::get_if<op::Reshape>(&m_transform);
    return reshape ? reshape->tensor : LazyTensor();
}

LazyTensor LazyTensorImpl::canonicalize_constant_shape() const {
    const auto* c = std::get_if<op::Const>(&m_transform);
    if (c == nullptr || c->m_node == nullptr || c->m_cached_type == ov::element::string) {
        return LazyTensor();
    }
    const ov::Shape flattened_shape{ov::shape_size(c->m_cached_shape)};
    if (c->m_cached_shape == flattened_shape) {
        if (!c->m_has_offset || c->m_canonical_offset) {
            return LazyTensor();
        }
        LazyTensor source;
        source.m_impl = std::make_shared<LazyTensorImpl>(*this);
        source.mark_canonical_offset();
        return source;
    }
    auto flattened = std::make_shared<ov::op::v0::Constant>(*c->m_node, flattened_shape);
    flattened->get_rt_info() = c->m_node->get_rt_info();
    LazyTensor source(flattened);
    const bool canonical = source.mark_canonical_offset();
    LazyTensor result;
    result.m_impl = std::make_shared<LazyTensorImpl>(op::Reshape(source, c->m_cached_shape, canonical));
    return result;
}

LazyTensor LazyTensorImpl::prepare_weight_source_types() const {
    auto prepared = std::make_shared<LazyTensorImpl>(*this);
    auto prepare_child = [](LazyTensor& child) {
        if (!child.m_impl) {
            return false;
        }
        auto typed = child.m_impl->prepare_weight_source_types();
        if (!typed) {
            return false;
        }
        child = std::move(typed);
        return true;
    };
    const bool changed = std::visit(overloaded{
                                        [](op::Const& constant) {
                                            if (!constant.m_has_offset || constant.m_cached_type != ov::element::f16 ||
                                                !constant.m_original_type.is_static() || constant.m_canonical_offset ||
                                                constant.m_record_original_type) {
                                                return false;
                                            }
                                            constant.m_record_original_type = true;
                                            return true;
                                        },
                                        [&prepare_child](op::Concat& op) {
                                            bool result = false;
                                            for (auto& tensor : op.tensors) {
                                                result = prepare_child(tensor) || result;
                                            }
                                            return result;
                                        },
                                        [&prepare_child](op::Unpack& op) {
                                            bool result = prepare_child(op.w);
                                            result = prepare_child(op.z) || result;
                                            return prepare_child(op.s) || result;
                                        },
                                        [&prepare_child](op::Permute& op) {
                                            return prepare_child(op.tensor);
                                        },
                                        [&prepare_child](op::Convert& op) {
                                            return prepare_child(op.tensor);
                                        },
                                        [&prepare_child](op::Subtract128& op) {
                                            return prepare_child(op.tensor);
                                        },
                                        [&prepare_child](op::Reshape& op) {
                                            return prepare_child(op.tensor);
                                        },
                                        [&prepare_child](op::Gather& op) {
                                            return prepare_child(op.w);
                                        },
                                    },
                                    prepared->m_transform);
    if (!changed) {
        return LazyTensor();
    }
    LazyTensor result;
    result.m_impl = std::move(prepared);
    return result;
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
                   [&vec](const op::Reshape& op) {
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

LazyTensor::LazyTensor(const std::shared_ptr<ov::op::v0::Constant>& const_ptr)
    : m_impl(std::make_shared<LazyTensorImpl>(op::Const(const_ptr))) {}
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

LazyTensor LazyTensor::reshape(const ov::Shape& shape) const {
    NPUW_ASSERT(m_impl && "Cannot reshape an uninitialized LazyTensor");
    LazyTensor new_lt;
    new_lt.m_impl = std::make_shared<LazyTensorImpl>(op::Reshape(*this, shape));
    return new_lt;
}

LazyTensor LazyTensor::reshape_source() const {
    return m_impl ? m_impl->reshape_source() : LazyTensor();
}

bool LazyTensor::mark_canonical_offset() {
    if (!m_impl) {
        return false;
    }
    auto* c = std::get_if<op::Const>(&m_impl->m_transform);
    if (c == nullptr || !c->mark_canonical_offset()) {
        return false;
    }
    m_impl->m_hash = c->hash();
    return true;
}

LazyTensor LazyTensor::canonicalize_constant_shape() const {
    if (m_impl) {
        const auto canonical = m_impl->canonicalize_constant_shape();
        if (canonical) {
            return canonical;
        }
    }
    return *this;
}

LazyTensor LazyTensor::prepare_weight_source_types() const {
    if (m_impl) {
        const auto prepared = m_impl->prepare_weight_source_types();
        if (prepared) {
            return prepared;
        }
    }
    return *this;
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

LazyTensor::Meta LazyTensor::eval_meta() const {
    if (!m_impl) {
        return {};
    }
    return m_impl->eval_meta();
}

void LazyTensor::read_weight(const ov::npuw::s11n::WeightsContext& ctx) {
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

const void* LazyTensor::const_data_ptr() const {
    if (!m_impl) {
        return nullptr;
    }
    return m_impl->const_data_ptr();
}

std::optional<std::size_t> LazyTensor::embedded_fingerprint() const {
    if (!m_impl) {
        return std::nullopt;
    }
    const auto* constant = std::get_if<op::Const>(&m_impl->m_transform);
    return constant ? constant->m_embedded_fingerprint : std::nullopt;
}

bool LazyTensor::is_duplicate_of(const LazyTensor& other, const ov::Tensor& allocated) const {
    const auto fingerprint = embedded_fingerprint();
    const auto other_fingerprint = other.embedded_fingerprint();
    if (fingerprint && other_fingerprint) {
        const auto meta = eval_meta();
        const auto other_meta = other.eval_meta();
        if (*fingerprint != *other_fingerprint || meta.type != other_meta.type || meta.shape != other_meta.shape) {
            return false;
        }
    } else if (*this != other) {
        return false;
    }
    if (m_impl && m_impl != other.m_impl && !std::holds_alternative<op::Const>(m_impl->m_transform) &&
        m_impl->has_embedded_source()) {
        if (m_impl->has_same_sources(*other.m_impl)) {
            return true;
        }
        const auto current = eval();
        const auto previous = allocated ? allocated : other.eval();
        if (!current || !previous || current.get_element_type() != previous.get_element_type() ||
            current.get_shape() != previous.get_shape() || current.get_byte_size() != previous.get_byte_size() ||
            !current.is_continuous() || !previous.is_continuous()) {
            return false;
        }
        return current.get_byte_size() == 0 ||
               std::memcmp(current.data(), previous.data(), current.get_byte_size()) == 0;
    }
    const void* source = const_data_ptr();
    ov::Tensor imported;
    if (!source && m_impl) {
        imported = m_impl->imported_const_for_comparison();
        if (imported) {
            source = imported.data();
        }
    }
    if (!source && m_impl && std::holds_alternative<op::Const>(m_impl->m_transform) && m_impl != other.m_impl) {
        return false;
    }
    const void* previous = nullptr;
    ov::Tensor previous_imported;
    if (allocated) {
        previous = allocated.data();
    } else {
        previous = other.const_data_ptr();
        if (!previous && other.m_impl) {
            previous_imported = other.m_impl->imported_const_for_comparison();
            if (previous_imported) {
                previous = previous_imported.data();
            }
        }
    }
    if (source && !previous) {
        return false;
    }
    if (source && previous && source != previous) {
        const auto meta = eval_meta();
        const auto size = ov::util::get_memory_size_safe(meta.type, meta.shape);
        OPENVINO_ASSERT(size, "Weights bank tensor size overflows");
        return std::memcmp(source, previous, *size) == 0;
    }
    return true;
}

std::vector<LazyTensor::Transform> LazyTensor::get_transformations() const {
    if (!m_impl) {
        return {};
    }

    std::vector<LazyTensor::Transform> transformations;
    m_impl->get_transformations(transformations);
    return transformations;
}

void LazyTensor::validate_weightless_serialization(const ov::npuw::s11n::BF16Cache& bf16_consts) const {
    for (const auto& transform : get_transformations()) {
        const auto* constant = std::get_if<op::Const>(&transform);
        if (!constant || !constant->m_has_offset || constant->m_cached_type != ov::element::f16) {
            continue;
        }
        const bool records_original_type =
            (constant->m_canonical_offset || constant->m_record_original_type) && constant->m_original_type.is_static();
        OPENVINO_ASSERT(records_original_type || bf16_consts.count({constant->m_offset, constant->m_byte_size}) == 0,
                        "Weightless f16 Const cannot record its original type in the legacy format; use a full cache");
    }
}

void LazyTensor::detach() {
    if (m_impl) {
        m_impl->detach();
    }
}

std::size_t LazyTensor::Hash::operator()(const LazyTensor& lt) const {
    return lt.get_hash();
}
