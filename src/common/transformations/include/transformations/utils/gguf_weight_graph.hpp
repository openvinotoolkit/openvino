// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "openvino/core/node_output.hpp"
#include "openvino/op/op.hpp"
#include "openvino/pass/pass.hpp"
#include "transformations/utils/gguf_quants.hpp"

namespace ov::frontend::gguf {

class DecodedGGUFConstant : public RuntimeAttribute {
public:
    OPENVINO_RTTI("DecodedGGUFConstant", "0", RuntimeAttribute);
    static void inherit(const Node& source, Node& replacement) {
        if (source.get_rt_info().count(get_type_info_static()))
            replacement.get_rt_info()[get_type_info_static()] = DecodedGGUFConstant{};
    }
    bool is_copyable() const override {
        return false;
    }
};

// The tensors extracted from one GGUF weight. Scales and zero point are empty for formats that do not use them.
struct WeightTensors {
    Tensor weight;
    Tensor scales;
    Tensor zero_point;
};

// Repacked tensor types and shape divisors shared by validation and allocation.
struct QuantLayout {
    element::Type weight_type;
    size_t weight_div;
    element::Type scale_type;
    size_t group_size;
    bool asymmetric;
};

struct GgufWeightView {
    const Tensor& data;
    const Shape& shape;
    GgufTensorType qtype;
    const std::string& source_name;
    bool fractional_zero_point = fractional_zero_point_enabled();
};

struct GgufBlockLayout {
    uint32_t items_per_block;
    uint32_t bytes_per_block;
};

OPENVINO_API GgufBlockLayout gguf_block_layout(uint32_t type);
OPENVINO_API element::Type gguf_native_element_type(uint32_t type);
OPENVINO_API size_t gguf_packed_byte_size(GgufTensorType type, const Shape& shape);
OPENVINO_API std::optional<QuantLayout> quant_layout(uint32_t type,
                                                     const std::string& name,
                                                     bool fractional_zero_point = fractional_zero_point_enabled());
using WeightTensorAllocator = std::function<Tensor(const element::Type&, const Shape&)>;
OPENVINO_API WeightTensors allocate_gguf_weight(const GgufWeightView& source,
                                                const Shape& shape,
                                                const WeightTensorAllocator& allocator = {});
OPENVINO_API void unpack_gguf_weight_into(const GgufWeightView& source, WeightTensors& destination);
OPENVINO_API bool gguf_is_q2_0_family(GgufTensorType type);

// Q3_K embedding tables keep centered i4 codes because plugins have no u3 Gather.
inline bool q3_k_keeps_i4(const std::string& name) {
    return name.find("token_embd") != std::string::npos;
}

// Construct a plain Constant or an f32-output decompression graph from already extracted tensors.
OPENVINO_API std::shared_ptr<Node> make_weight_node(const WeightTensors& tensors,
                                                    GgufTensorType qtype,
                                                    const std::string& name = "weight");
// Convert a supplied decoder's packed bytes for logical shape [rows, cols], keeping the original weight role.
OPENVINO_API std::shared_ptr<Node> make_weight_node(const Tensor& data,
                                                    GgufTensorType qtype,
                                                    const Shape& logical_shape,
                                                    const std::string& name = "");
OPENVINO_API std::shared_ptr<Node> make_weight_node(const Tensor& data,
                                                    const std::string& quant_type,
                                                    const Shape& logical_shape,
                                                    const std::string& name = "");
OPENVINO_API GgufTensorType gguf_type_from_name(const std::string& quant_type);
OPENVINO_API Shape mxfp4_packed_shape(const Shape& shape);
// Return nullptr when data does not match the ternary packed-row representation.
OPENVINO_API std::shared_ptr<Node> gather_packed_u2_rows(const Output<Node>& data, const Output<Node>& indices);
OPENVINO_API void gather_packed_rows(const std::shared_ptr<Model>& model);
OPENVINO_API void fold_hadamard_input_signs(const std::shared_ptr<Model>& model);
OPENVINO_API void normalize_u2_zero_points(const std::shared_ptr<Model>& model);
using HadamardConstant = std::function<Output<Node>(element::Type, const Shape&, const std::vector<int64_t>&)>;
OPENVINO_API Output<Node> hadamard_butterfly(Output<Node> input,
                                             int64_t block,
                                             bool keep_fp32,
                                             const HadamardConstant& constant);
OPENVINO_API void decompose_hadamard(Output<Node> input);
OPENVINO_API void mark_hadamard_block(Node& rotation, int64_t block);
OPENVINO_API void mark_hadamard_input_sign(Node& node);
OPENVINO_API bool has_hadamard_input_sign(const RTMap& rt_info);
OPENVINO_API Output<Node> gather_weight_rows(const Output<Node>& data, const Output<Node>& indices);

}  // namespace ov::frontend::gguf

namespace ov::op::internal {

class OPENVINO_API GGUFFileWeight : public Op {
public:
    OPENVINO_OP("GGUFFileWeight", "gguf_file", Op);

    GGUFFileWeight() = default;
    GGUFFileWeight(const Output<Node>& bytes,
                   Shape shape,
                   uint32_t type,
                   std::string source_name,
                   std::vector<int64_t> columns = {},
                   bool fractional_zero_point = frontend::gguf::fractional_zero_point_enabled());
    GGUFFileWeight(const OutputVector& fragments,
                   Shape shape,
                   uint32_t type,
                   std::string source_name,
                   std::vector<int64_t> columns = {},
                   bool fractional_zero_point = frontend::gguf::fractional_zero_point_enabled());

    bool visit_attributes(AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;
    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& inputs) const override;
    bool has_evaluate() const override;
    bool evaluate(TensorVector& outputs, const TensorVector& inputs) const override;
    bool constant_fold(OutputVector&, const OutputVector&) override;
    uint32_t get_gguf_type() const {
        return m_type;
    }
    bool has_column_selection() const {
        return !m_columns.empty();
    }
    const Shape& get_source_shape() const {
        return m_shape;
    }
    const std::vector<int64_t>& get_columns() const {
        return m_columns;
    }
    element::Type get_compatibility_weight_type() const;
    std::shared_ptr<Node> materialize() const;

private:
    Shape m_shape;
    uint32_t m_type = 0;
    std::string m_source_name;
    std::vector<int64_t> m_columns;
    bool m_fractional_zero_point = false;
};

}  // namespace ov::op::internal

namespace ov::pass {

/**
 * @brief Lowers deferred GGUF file weights to graphs that backends can compile.
 *
 * Before: packed Constant fragments -> GGUFFileWeight -> consumers.
 * After: compatibility weight graph -> consumers. The graph can contain decoded
 * codes, scales, and optional zero points, depending on the weight format.
 * The pass applies to GGUFFileWeight nodes, including those in nested subgraphs,
 * and honors their stored conversion policy and row/column selections.
 * When u2 weights are lowered, the pass also rewrites packed gathers, folds
 * Hadamard input signs, and normalizes ternary zero points.
 *
 * Set mark_decoded_constants to let NPUW retain the generated Constant buffers
 * for export through owning tensor views rather than making snapshot copies.
 */
class OPENVINO_API ConvertGGUFFileWeights : public ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ConvertGGUFFileWeights");
    explicit ConvertGGUFFileWeights(bool mark_decoded_constants = false)
        : m_mark_decoded_constants(mark_decoded_constants) {}
    bool run_on_model(const std::shared_ptr<Model>& model) override;

private:
    bool m_mark_decoded_constants;
};

}  // namespace ov::pass