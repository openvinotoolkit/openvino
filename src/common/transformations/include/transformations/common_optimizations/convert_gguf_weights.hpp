#pragma once

#include "openvino/op/op.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/pass/pass.hpp"

namespace ov::op::internal {
class OPENVINO_API GGUFFileWeight : public Op {
public:
    OPENVINO_OP("GGUFFileWeight", "gguf_file", Op);
    GGUFFileWeight() = default;
    GGUFFileWeight(const Output<Node>& bytes, Shape shape, uint32_t type, std::string source_name,
                   std::vector<int64_t> columns = {});
    GGUFFileWeight(const OutputVector& fragments, Shape shape, uint32_t type, std::string source_name,
                   std::vector<int64_t> columns);
    std::shared_ptr<v0::Constant> packed_bytes() const;
    bool visit_attributes(AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;
    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& inputs) const override;
    std::shared_ptr<Node> to_compatibility_graph() const;
    uint32_t get_gguf_type() const { return m_type; }
    bool has_column_selection() const { return !m_columns.empty(); }
    const Shape& get_source_shape() const { return m_shape; }
    const std::vector<int64_t>& get_columns() const { return m_columns; }

private:
    Shape m_shape;
    uint32_t m_type = 0;
    std::string m_source_name;
    std::vector<int64_t> m_columns;
};
}  // namespace ov::op::internal

namespace ov::pass {
inline bool is_gguf_file_model(const Model& model) {
    return model.has_rt_info("gguf_file", "source") && model.get_rt_info<std::string>("gguf_file", "source") == "GGUF";
}

class OPENVINO_API ConvertGGUFFileWeights : public ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ConvertGGUFFileWeights");
    bool run_on_model(const std::shared_ptr<Model>& model) override;
};
}  // namespace ov::pass