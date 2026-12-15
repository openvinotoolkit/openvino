#pragma once

#include "openvino/core/type/element_type.hpp"
#include "primitive.hpp"

namespace cldnn {

struct gather_gguf : public primitive_base<gather_gguf> {
    CLDNN_DECLARE_PRIMITIVE(gather_gguf)

    gather_gguf() : primitive_base("", {}) {}

    gather_gguf(const primitive_id& id,
                const input_info& weights,
                const input_info& indices,
                ov::element::Type weight_type,
                int64_t vocab_size,
                int64_t hidden_size)
        : primitive_base(id, {weights, indices}, 1, {optional_data_type{data_types::f16}}),
          weight_type(weight_type),
          vocab_size(vocab_size),
          hidden_size(hidden_size) {}

    ov::element::Type weight_type = ov::element::dynamic;
    int64_t vocab_size = 0;
    int64_t hidden_size = 0;

    size_t hash() const override {
        auto seed = primitive::hash();
        seed = hash_combine(seed, static_cast<size_t>(static_cast<ov::element::Type_t>(weight_type)));
        seed = hash_combine(seed, vocab_size);
        return hash_combine(seed, hidden_size);
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs))
            return false;
        const auto& other = downcast<const gather_gguf>(rhs);
        return weight_type == other.weight_type && vocab_size == other.vocab_size && hidden_size == other.hidden_size;
    }

    void save(BinaryOutputBuffer& buffer) const override {
        primitive_base<gather_gguf>::save(buffer);
        buffer << static_cast<int64_t>(static_cast<ov::element::Type_t>(weight_type));
        buffer << vocab_size << hidden_size;
    }

    void load(BinaryInputBuffer& buffer) override {
        primitive_base<gather_gguf>::load(buffer);
        int64_t type_id = 0;
        buffer >> type_id >> vocab_size >> hidden_size;
        weight_type = ov::element::Type(static_cast<ov::element::Type_t>(type_id));
    }
};

}  // namespace cldnn