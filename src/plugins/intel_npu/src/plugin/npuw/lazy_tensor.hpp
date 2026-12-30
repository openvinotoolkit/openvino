// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <variant>

#include "openvino/op/constant.hpp"
#include "openvino/runtime/shared_buffer.hpp"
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
class Reshape;
}  // namespace op

// Set by a transformation which re-creates a weight Constant over the same buffer with another shape.
// Holds the original ov::Shape: LazyTensor then records the Constant as a Reshape of the original one,
// so it shares the allocation with the models which kept the original Constant.
inline constexpr const char* kOriginalShapeRtInfo = "npuw_original_shape";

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
                                   ov::npuw::weights::op::Subtract128,
                                   ov::npuw::weights::op::Reshape>;

    LazyTensor() = default;
    LazyTensor(const std::shared_ptr<ov::op::v0::Constant>& const_ptr);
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
    // Same data under another shape. The weights bank never allocates a Reshape: it registers the source
    // on its own and exposes the source's allocation under the new shape.
    LazyTensor reshape(const ov::Shape& shape) const;
    // The source of a Reshape, or an empty LazyTensor for any other transformation
    LazyTensor get_source_of_reshape() const;
    // A view of the evaluated source of a Reshape under the Reshape's shape
    ov::Tensor get_reshaped_view_tensor(const ov::Tensor& owner) const;

    bool operator==(const LazyTensor& other) const;
    bool operator!=(const LazyTensor& other) const;
    // True if both refer to the same object, not just to equal transformations
    bool is_same_object(const LazyTensor& other) const;

    ov::Tensor eval() const;
    std::size_t get_hash() const;
    std::vector<Transform> get_transformations() const;
    void detach();

    struct Meta {
        ov::Shape shape;
        ov::element::Type type;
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
    explicit Const(const std::shared_ptr<ov::op::v0::Constant>& n);
    std::size_t hash() const;
    bool operator==(const Const& other) const;
    ov::Tensor eval() const;
    LazyTensor::Meta eval_meta() const;
    void read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx);
    void detach();
    void serialize(ov::npuw::orc::Stream& stream);

private:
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

class Reshape {
    friend struct ov::npuw::weights::LazyTensorImpl;

public:
    static constexpr std::uint16_t kVersion = 0u;

    Reshape() = default;
    Reshape(const LazyTensor& source, const ov::Shape& shape);

    const LazyTensor& source() const {
        return tensor;
    }
    std::size_t hash() const;
    bool operator==(const Reshape& other) const;
    ov::Tensor eval() const;
    ov::Tensor view(const ov::Tensor& owner) const;
    LazyTensor::Meta eval_meta() const;
    void read_weight(const ov::npuw::s11n::ImportWeightsContext& ctx);
    void detach();
    void serialize(ov::npuw::orc::Stream& stream);

private:
    LazyTensor tensor;
    ov::Shape shape;
    // Kept here so the meta is available after the source is detached
    ov::element::Type type;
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
