#pragma once

#include "intel_gpu/primitives/gather_gguf.hpp"
#include "primitive_inst.h"

namespace cldnn {

using gather_gguf_node = typed_program_node<gather_gguf>;

template <>
class typed_primitive_inst<gather_gguf> : public typed_primitive_inst_base<gather_gguf> {
    using parent = typed_primitive_inst_base<gather_gguf>;

public:
    using parent::parent;

    template <typename ShapeType>
    static std::vector<layout> calc_output_layouts(const gather_gguf_node& node, const kernel_impl_params& params);
    static layout calc_output_layout(const gather_gguf_node& node, const kernel_impl_params& params);
    static std::string to_string(const gather_gguf_node& node);
};

using gather_gguf_inst = typed_primitive_inst<gather_gguf>;

}  // namespace cldnn