// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <variant>

#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/iremote_context.hpp"
#include "openvino/runtime/itensor.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/runtime/so_ptr.hpp"
#include "openvino/runtime/tensor.hpp"
#include "openvino/util/mmap_object.hpp"
#include "serialization.hpp"

namespace ov {
namespace npuw {
namespace weights {
// Forward declaration
class LazyTensor;
struct LazyTensorImpl;

namespace op {
class Const;
class Concat;
class Unpack;
class Permute;
class Convert;
class Gather;
class Subtract128;
}  // namespace op

class LazyTensor {
public:
    class Hash {
    public:
        std::size_t operator()(const LazyTensor& lt) const;
    };

    using Transform = std::variant<ov::npuw::weights::op::Const,
                                   ov::npuw::weights::op::Concat,
                                   ov::npuw::weights::op::Unpack,
                                   ov::npuw::weights::op::Permute,
                                   ov::npuw::weights::op::Convert,
                                   ov::npuw::weights::op::Gather,
                                   ov::npuw::weights::op::Subtract128>;

    LazyTensor() = default;
    // weight_sharing_ctx: the context of the shared weights (see op::Const), may be empty
    LazyTensor(const std::shared_ptr<ov::op::v0::Constant>& const_ptr,
               const std::shared_ptr<ov::weight_sharing::Context>& weight_sharing_ctx = nullptr);
    LazyTensor(const std::vector<LazyTensor>& to_concat, const std::size_t axis);  // construct from concat
    LazyTensor(const LazyTensor& cw,
               const LazyTensor& cz,
               const LazyTensor& cs,
               const ov::element::Type& type,
               const ov::Shape& shape);  // construct from unpack
    LazyTensor(const LazyTensor& cw,
               const ov::Tensor& t,
               const ov::element::Type& dst_type,
               const ov::Shape& dst_shape);  // construct from nf4_gather

    LazyTensor permute(const std::vector<std::size_t>& axes);
    LazyTensor convert(const ov::element::Type& type);
    LazyTensor subtract_128();

    bool operator==(const LazyTensor& other) const;
    bool operator!=(const LazyTensor& other) const;

    ov::Tensor eval() const;
    std::size_t get_hash() const;
    std::vector<Transform> get_transformations() const;
    void detach();

    // TODO/REVIEW: Returns a new context holding only the entries of the shared weight this LazyTensor is (its
    // source and its (source_id, constant_id) meta) to be merged into the weights bank context.
    // Only a shared op::Const answers; transformations and non-shared constants return nullptr.
    std::shared_ptr<ov::weight_sharing::Context> get_weight_sharing_ctx() const;

    struct Meta;
    // Allocates the tensor described by a Meta in the given remote context (see Meta::createTensor())
    struct MetaTensorAllocationStrategy {
        virtual ~MetaTensorAllocationStrategy() = default;
        virtual ov::SoPtr<ov::ITensor> operator()(ov::SoPtr<ov::IRemoteContext> ctx, const Meta& meta) const = 0;
    };

    struct Meta {
        Meta() = default;
        Meta(
            ov::Shape shape,
            ov::element::Type type,
            std::shared_ptr<MetaTensorAllocationStrategy> tensor_alloc_strategy = getDefaultTensorAllocationStrategy());
        ov::Shape shape;
        ov::element::Type type;
        // Factory dispatcher: creates the tensor with the allocation strategy of this Meta.
        // The default strategy allocates a host tensor in ctx; a shared Const provides a strategy which imports the
        // shared weight instead (a WeightSharingTensorView: no allocation, no copy) or, if the import is refused,
        // falls back to the default strategy.
        ov::SoPtr<ov::ITensor> createTensor(ov::SoPtr<ov::IRemoteContext> ctx) const;

    private:
        static std::shared_ptr<MetaTensorAllocationStrategy> getDefaultTensorAllocationStrategy();
        std::shared_ptr<MetaTensorAllocationStrategy> tensor_allocation_strategy = getDefaultTensorAllocationStrategy();
    };
    Meta eval_meta() const;

    void read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx);
    operator bool() const;

private:
    friend void ov::npuw::orc::serialize(ov::npuw::orc::Stream& stream, LazyTensor& var);
    void serialize(ov::npuw::orc::Stream& stream);
    std::shared_ptr<LazyTensorImpl> m_impl = nullptr;
};

namespace op {
// These v0 payloads are now part of the frozen on-wire baseline. Any new field
// or semantic change must be introduced through a versioned successor payload
// instead of changing the existing v0 layout.
class Const {
    friend struct ov::npuw::weights::LazyTensorImpl;

public:
    static constexpr std::uint16_t kVersion = 0u;

    Const() = default;
    // A Const is *shared* when its constant is registered in weight_sharing_ctx (the constant's
    // (source_id, constant_id) is in the weight registry and the constant views exactly the registered region).
    // A shared Const evaluates to a view over its source (no copy) which owns the source: the source lives as long
    // as its last user (the constant until detach(), the views stored by the weights bank or by host closures).
    explicit Const(const std::shared_ptr<ov::op::v0::Constant>& n,
                   const std::shared_ptr<ov::weight_sharing::Context>& weight_sharing_ctx = nullptr);
    std::size_t hash() const;
    bool operator==(const Const& other) const;
    ov::Tensor eval() const;
    LazyTensor::Meta eval_meta() const;
    void read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx);
    void detach();
    void serialize(ov::npuw::orc::Stream& stream);

    bool is_shared() const;
    std::shared_ptr<ov::weight_sharing::Context> get_weight_sharing_ctx() const;

private:
    ov::weight_sharing::WeightBuffer get_shared_source() const;
    ov::Tensor shared_view() const;

    // Checks the deserialized weight description (type/shape/offset/byte_size) against the
    // size of the weights storage it is about to be read from. Throws if it does not fit.
    void validate_weight_range(std::size_t weights_size) const;

    std::shared_ptr<ov::op::v0::Constant> m_node = nullptr;
    ov::element::Type m_cached_type;
    ov::Shape m_cached_shape;
    const void* m_cached_ptr = nullptr;
    std::size_t m_offset = 0;
    std::size_t m_byte_size = 0;
    ov::Tensor m_read_from_bin;
    std::string m_weights_path;
    ov::FileHandleProvider m_handle_provider = nullptr;
    mutable ov::npuw::s11n::WeightsPtr m_mmaped_weights = nullptr;
    // FIXME: special case when a new Constant was added into the model,
    // then made into LazyTensor during folding. We need to keep a copy of it,
    // so during weightless deserialization we can access it.
    mutable ov::Tensor m_copied_if_not_in_model;

    // Shared weight (not serialized, see the constructor). The context is kept after detach(): a shared Const
    // can still be evaluated through it while its source is alive.
    std::shared_ptr<ov::weight_sharing::Context> m_weight_sharing_ctx = nullptr;
    // The source of a shared constant not present in the weights file (no weightless cache attribute): kept for
    // export (see serialize()), like m_copied_if_not_in_model keeps a copy of a non-shared one.
    ov::weight_sharing::WeightBuffer m_source_for_export = nullptr;
    ov::weight_sharing::DataID m_source_id = ov::weight_sharing::invalid_source_id;
    ov::weight_sharing::DataID m_constant_id = ov::weight_sharing::invalid_constant_id;
    bool m_has_weightless_cache_attr = false;
};

class Concat {
    friend struct ov::npuw::weights::LazyTensorImpl;

public:
    static constexpr std::uint16_t kVersion = 0u;

    Concat() = default;
    Concat(const std::vector<LazyTensor>& _tensors, std::size_t _axis) : tensors(_tensors), axis(_axis) {}

    std::size_t hash() const;
    bool operator==(const Concat& other) const;
    ov::Tensor eval() const;
    LazyTensor::Meta eval_meta() const;
    void read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx);
    void detach();
    void serialize(ov::npuw::orc::Stream& stream);

private:
    std::vector<LazyTensor> tensors;
    std::size_t axis = 0;
};

class Unpack {
    friend struct ov::npuw::weights::LazyTensorImpl;

public:
    static constexpr std::uint16_t kVersion = 0u;

    Unpack() = default;
    Unpack(const LazyTensor& _w, const LazyTensor& _z, const LazyTensor& _s, ov::element::Type _type, ov::Shape _shape)
        : w(_w),
          z(_z),
          s(_s),
          type(_type),
          shape(_shape) {}

    std::size_t hash() const;
    bool operator==(const Unpack& other) const;
    ov::Tensor eval() const;
    LazyTensor::Meta eval_meta() const;
    void read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx);
    void detach();
    void serialize(ov::npuw::orc::Stream& stream);

private:
    LazyTensor w, z, s;
    ov::element::Type type;
    ov::Shape shape;
};

class Permute {
    friend struct ov::npuw::weights::LazyTensorImpl;

public:
    static constexpr std::uint16_t kVersion = 0u;

    Permute() = default;
    Permute(const LazyTensor& _tensor, const std::vector<std::size_t>& _axes) : tensor(_tensor), axes(_axes) {}

    std::size_t hash() const;
    bool operator==(const Permute& other) const;
    ov::Tensor eval() const;
    LazyTensor::Meta eval_meta() const;
    void read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx);
    void detach();
    void serialize(ov::npuw::orc::Stream& stream);

private:
    LazyTensor tensor;
    std::vector<std::size_t> axes;
};

class Convert {
    friend struct ov::npuw::weights::LazyTensorImpl;

public:
    static constexpr std::uint16_t kVersion = 0u;

    Convert() = default;
    Convert(const LazyTensor& _tensor, ov::element::Type _type) : tensor(_tensor), type(_type) {}

    std::size_t hash() const;
    bool operator==(const Convert& other) const;
    ov::Tensor eval() const;
    LazyTensor::Meta eval_meta() const;
    void read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx);
    void detach();
    void serialize(ov::npuw::orc::Stream& stream);

private:
    LazyTensor tensor;
    ov::element::Type type;
};

class Subtract128 {
    friend struct ov::npuw::weights::LazyTensorImpl;

public:
    static constexpr std::uint16_t kVersion = 0u;

    Subtract128() = default;
    explicit Subtract128(const LazyTensor& source) : tensor(source) {}

    std::size_t hash() const;
    bool operator==(const Subtract128& other) const;
    ov::Tensor eval() const;
    LazyTensor::Meta eval_meta() const;
    void read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx);
    void detach();
    void serialize(ov::npuw::orc::Stream& stream);

private:
    LazyTensor tensor;
};

class Gather {
    friend struct ov::npuw::weights::LazyTensorImpl;

public:
    static constexpr std::uint16_t kVersion = 0u;

    Gather() = default;
    Gather(const LazyTensor& _w, const ov::Tensor& _t, const ov::element::Type& _dst_type, const ov::Shape& _dst_shape)
        : w(_w),
          t(_t),
          dst_type(_dst_type),
          dst_shape(_dst_shape) {}

    std::size_t hash() const;
    bool operator==(const Gather& other) const;
    ov::Tensor eval() const;
    LazyTensor::Meta eval_meta() const;
    void read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx);
    void detach();
    void serialize(ov::npuw::orc::Stream& stream);

private:
    LazyTensor w;
    ov::Tensor t;
    ov::element::Type dst_type;
    ov::Shape dst_shape;
};
}  // namespace op

}  // namespace weights
}  // namespace npuw
}  // namespace ov
