// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/op/op.hpp"

namespace ov::intel_npu::op {

/**
 * @brief NPU-owned stand-in for a user custom operation that is implemented by a prebuilt SHAVE kernel.
 *
 * The NPU plugin replaces every user custom op that has a matching custom kernel config entry with this op before
 * the model is serialized for the compiler, so the compiler does not have to load the user's extension library into
 * its own OpenVINO core. The op carries the per-instance data (kernel id, the scalar kernel parameters in visit order,
 * static output types and shapes). The per-kernel resources (kernel config and ELF) are stored once per model, in the
 * model runtime info under KERNELS_RT_INFO_KEY, see set_kernel_resources() / get_kernel_resources().
 *
 * The serialized attributes and the kernel table form a versioned contract between the plugin and the compiler, see
 * SCHEMA_VERSION.
 */
class NPUCustomOp : public ::ov::op::Op {
public:
    OPENVINO_OP("NPUCustomOp", "intel_npu", Op);

    /// Version of the serialized attribute format. Bump it on any incompatible change.
    static constexpr int64_t SCHEMA_VERSION = 1;

    /// Scalar parameter types accepted by the compiler for custom kernels.
    enum class ParamType { boolean, i8, i16, i32, i64, u8, u16, u32, u64, f32, f64 };

    /// One scalar kernel parameter. The value is kept in its canonical text form, which round-trips exactly.
    struct Param {
        std::string name;
        ParamType type;
        std::string value;

        bool operator==(const Param& other) const {
            return name == other.name && type == other.type && value == other.value;
        }
    };

    struct Output {
        ov::element::Type type;
        ov::Shape shape;

        bool operator==(const Output& other) const {
            return type == other.type && shape == other.shape;
        }
    };

    struct Attributes {
        /// Unique id of the kernel; the original op type name. Matched against the kernel config, keys the kernel
        /// table of the model and is used as the kernel entry symbol by the compiler.
        std::string kernel_id;
        /// "<opset>::<type>" of the replaced op, kept for diagnostics only.
        std::string original_type;
        /// Scalar kernel parameters in the order the original op visited them.
        std::vector<Param> params;
        /// Static output element types and shapes, inferred by the original op.
        std::vector<Output> outputs;

        bool operator==(const Attributes& other) const {
            return kernel_id == other.kernel_id && original_type == other.original_type && params == other.params &&
                   outputs == other.outputs;
        }
    };

    /// Resources of one kernel, shared by all the NPUCustomOps with the same kernel_id.
    struct KernelResources {
        /// The <CustomLayer> element of the kernel config for this kernel, as XML text.
        std::string config;
        /// Platform the kernel ELF was selected for (e.g. "4000"); empty if not platform specific.
        std::string platform;
        /// The kernel ELF binary.
        std::vector<uint8_t> elf;

        bool operator==(const KernelResources& other) const {
            return config == other.config && platform == other.platform && elf == other.elf;
        }
    };

    /// Model runtime info key of the kernel table: <key>/<kernel_id>/{config, platform, elf (base64)}.
    static constexpr const char* KERNELS_RT_INFO_KEY = "npu_custom_kernels";

    NPUCustomOp() = default;

    NPUCustomOp(const OutputVector& inputs, Attributes attributes);

    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& new_args) const override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;

    const Attributes& get_attributes() const;

    // Kernel table in the model runtime info
    static void set_kernel_resources(ov::Model& model, const std::string& kernel_id, const KernelResources& resources);
    static bool has_kernel_resources(const ov::Model& model, const std::string& kernel_id);
    /// Throws if the model has no resources for the kernel.
    static KernelResources get_kernel_resources(const ov::Model& model, const std::string& kernel_id);

    static std::string to_string(ParamType type);
    static ParamType param_type_from_string(const std::string& type);

    // Typed accessors for Param::value. They throw if the requested type does not match Param::type.
    static bool get_bool(const Param& param);
    static int64_t get_int(const Param& param);
    static uint64_t get_uint(const Param& param);
    static double get_float(const Param& param);

    // Builders for Param with the canonical text form of the value.
    static Param make_param(const std::string& name, bool value);
    static Param make_param(const std::string& name, ParamType type, int64_t value);
    static Param make_param(const std::string& name, ParamType type, uint64_t value);
    static Param make_param(const std::string& name, float value);
    static Param make_param(const std::string& name, double value);

    // Encoding of the attributes in the serialized IR; exposed for tests and for the compiler importer.
    static std::string encode_params(const std::vector<Param>& params);
    static std::vector<Param> decode_params(const std::string& text);
    static std::string encode_outputs(const std::vector<Output>& outputs);
    static std::vector<Output> decode_outputs(const std::string& text);
    static std::string encode_base64(const std::vector<uint8_t>& data);
    static std::vector<uint8_t> decode_base64(const std::string& text);

private:
    int64_t m_schema_version = SCHEMA_VERSION;
    Attributes m_attributes{};
};

}  // namespace ov::intel_npu::op
