// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>

#include "openvino/op/op.hpp"

namespace intel_npu::megakernel {

// The type name is the <CustomLayer name> of the kernel's XML and the op's unique id for the NPU compiler.
inline constexpr const char* kKernelOpName = "PrebuiltKernel";

// The op a prebuilt kernel is launched through: one u8 input (the kernel's control block), one u8 output of the input's
// shape. It has no attributes on purpose: the compiler appends every scalar attribute to the kernel parameters before
// the tile and SHAVE counts and the DMA release descriptors, which the kernel wrapper reads at fixed offsets.
class PrebuiltKernel : public ov::op::Op {
public:
    // OPENVINO_OP(kKernelOpName) with the precomputed hash of the type info cleared. The NPU compiler beside the
    // runtime looks the type up by the hash algorithm it was built with; with no hash stored every OpenVINO computes
    // its own and compares names, which is the state OpenVINO accepts for binaries built with older headers.
    static const ov::DiscreteTypeInfo& get_type_info_static() {
        static const ov::DiscreteTypeInfo info = [] {
            ov::DiscreteTypeInfo t{kKernelOpName, "extension", &ov::op::Op::get_type_info_static()};
            static_assert(sizeof(ov::DiscreteTypeInfo) == 4 * sizeof(std::size_t),
                          "DiscreteTypeInfo changed: find its hash member again");
            reinterpret_cast<std::size_t*>(&t)[3] = 0;  // hash_value, the last member
            return t;
        }();
        return info;
    }
    const ov::DiscreteTypeInfo& get_type_info() const override {
        return get_type_info_static();
    }

    PrebuiltKernel() = default;
    explicit PrebuiltKernel(const ov::OutputVector& args) : Op(args) {
        constructor_validate_and_infer_types();
    }
    void validate_and_infer_types() override {
        set_output_type(0, ov::element::u8, get_input_partial_shape(0));
    }
    bool visit_attributes(ov::AttributeVisitor&) override {
        return true;
    }
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& args) const override {
        return std::make_shared<PrebuiltKernel>(args);
    }
};

}  // namespace intel_npu::megakernel
