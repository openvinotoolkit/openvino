#include "gather_gguf_inst.h"

#include "json_object.h"
#include "primitive_type_base.h"

namespace ov::intel_gpu {

const std::vector<std::shared_ptr<cldnn::ImplementationManager>>& Registry<cldnn::gather_gguf>::get_implementations() {
    static const std::vector<std::shared_ptr<cldnn::ImplementationManager>> implementations;
    return implementations;
}

}  // namespace ov::intel_gpu

namespace cldnn {

GPU_DEFINE_PRIMITIVE_TYPE_ID(gather_gguf)

layout gather_gguf_inst::calc_output_layout(const gather_gguf_node& node, const kernel_impl_params& params) {
    return calc_output_layouts<ov::PartialShape>(node, params).front();
}

template <typename ShapeType>
std::vector<layout> gather_gguf_inst::calc_output_layouts(const gather_gguf_node&, const kernel_impl_params& params) {
    auto shape = params.input_layouts[1].get<ShapeType>();
    shape.push_back(ov::Dimension(params.typed_desc<gather_gguf>()->hidden_size));
    return {layout{shape, data_types::f16, format::get_default_format(shape.size())}};
}

template std::vector<layout> gather_gguf_inst::calc_output_layouts<ov::PartialShape>(const gather_gguf_node&,
                                                                                 const kernel_impl_params&);

std::string gather_gguf_inst::to_string(const gather_gguf_node& node) {
    auto json = node.desc_to_json();
    const auto desc = node.get_primitive();
    json_composite info;
    info.add("weight_type", desc->weight_type.get_type_name());
    info.add("vocab_size", desc->vocab_size);
    info.add("hidden_size", desc->hidden_size);
    json->add("gather_gguf info", info);
    std::stringstream output;
    json->dump(output);
    return output.str();
}

}  // namespace cldnn