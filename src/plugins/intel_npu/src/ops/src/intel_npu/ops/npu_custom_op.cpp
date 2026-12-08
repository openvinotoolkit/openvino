// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/ops/npu_custom_op.hpp"

#include <array>
#include <charconv>
#include <limits>

#include "openvino/core/except.hpp"

namespace ov::intel_npu::op {

namespace {

constexpr char ITEM_SEPARATOR = ';';
constexpr char FIELD_SEPARATOR = ':';
constexpr char DIM_SEPARATOR = ',';

constexpr std::array<std::pair<NPUCustomOp::ParamType, const char*>, 11> PARAM_TYPE_NAMES{{
    {NPUCustomOp::ParamType::boolean, "boolean"},
    {NPUCustomOp::ParamType::i8, "i8"},
    {NPUCustomOp::ParamType::i16, "i16"},
    {NPUCustomOp::ParamType::i32, "i32"},
    {NPUCustomOp::ParamType::i64, "i64"},
    {NPUCustomOp::ParamType::u8, "u8"},
    {NPUCustomOp::ParamType::u16, "u16"},
    {NPUCustomOp::ParamType::u32, "u32"},
    {NPUCustomOp::ParamType::u64, "u64"},
    {NPUCustomOp::ParamType::f32, "f32"},
    {NPUCustomOp::ParamType::f64, "f64"},
}};

std::vector<std::string> split(const std::string& text, char separator) {
    std::vector<std::string> items;
    if (text.empty()) {
        return items;
    }
    size_t begin = 0;
    while (true) {
        const auto end = text.find(separator, begin);
        items.push_back(text.substr(begin, end == std::string::npos ? std::string::npos : end - begin));
        if (end == std::string::npos) {
            return items;
        }
        begin = end + 1;
    }
}

bool is_valid_param_name(const std::string& name) {
    if (name.empty()) {
        return false;
    }
    for (const char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                        c == '.' || c == '-';
        if (!ok) {
            return false;
        }
    }
    return true;
}

bool is_signed(NPUCustomOp::ParamType type) {
    using T = NPUCustomOp::ParamType;
    return type == T::i8 || type == T::i16 || type == T::i32 || type == T::i64;
}

bool is_unsigned(NPUCustomOp::ParamType type) {
    using T = NPUCustomOp::ParamType;
    return type == T::u8 || type == T::u16 || type == T::u32 || type == T::u64;
}

bool is_floating(NPUCustomOp::ParamType type) {
    return type == NPUCustomOp::ParamType::f32 || type == NPUCustomOp::ParamType::f64;
}

template <typename T>
T parse_number(const std::string& text, const std::string& what) {
    T value{};
    const auto* begin = text.data();
    const auto* end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    OPENVINO_ASSERT(ec == std::errc() && ptr == end, "NPUCustomOp: cannot parse ", what, " from '", text, "'");
    return value;
}

template <typename T>
std::string format_number(T value) {
    // Large enough for the shortest round-trip representation of any double / 64-bit integer.
    std::array<char, 64> buffer{};
    const auto [ptr, ec] = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
    OPENVINO_ASSERT(ec == std::errc(), "NPUCustomOp: cannot format a number");
    return std::string(buffer.data(), ptr);
}

void check_int_range(NPUCustomOp::ParamType type, int64_t value) {
    using T = NPUCustomOp::ParamType;
    int64_t lo = std::numeric_limits<int64_t>::min();
    int64_t hi = std::numeric_limits<int64_t>::max();
    switch (type) {
    case T::i8:
        lo = std::numeric_limits<int8_t>::min();
        hi = std::numeric_limits<int8_t>::max();
        break;
    case T::i16:
        lo = std::numeric_limits<int16_t>::min();
        hi = std::numeric_limits<int16_t>::max();
        break;
    case T::i32:
        lo = std::numeric_limits<int32_t>::min();
        hi = std::numeric_limits<int32_t>::max();
        break;
    default:
        break;
    }
    OPENVINO_ASSERT(value >= lo && value <= hi,
                    "NPUCustomOp: value ",
                    value,
                    " is out of range for ",
                    NPUCustomOp::to_string(type));
}

void check_uint_range(NPUCustomOp::ParamType type, uint64_t value) {
    using T = NPUCustomOp::ParamType;
    uint64_t hi = std::numeric_limits<uint64_t>::max();
    switch (type) {
    case T::u8:
        hi = std::numeric_limits<uint8_t>::max();
        break;
    case T::u16:
        hi = std::numeric_limits<uint16_t>::max();
        break;
    case T::u32:
        hi = std::numeric_limits<uint32_t>::max();
        break;
    default:
        break;
    }
    OPENVINO_ASSERT(value <= hi, "NPUCustomOp: value ", value, " is out of range for ", NPUCustomOp::to_string(type));
}

// Checks that the text value is a canonical value of the given type.
void validate_value(const NPUCustomOp::Param& param) {
    using T = NPUCustomOp::ParamType;
    if (param.type == T::boolean) {
        OPENVINO_ASSERT(param.value == "true" || param.value == "false",
                        "NPUCustomOp: invalid boolean value '",
                        param.value,
                        "' for parameter '",
                        param.name,
                        "'");
    } else if (is_signed(param.type)) {
        check_int_range(param.type, parse_number<int64_t>(param.value, "parameter " + param.name));
    } else if (is_unsigned(param.type)) {
        check_uint_range(param.type, parse_number<uint64_t>(param.value, "parameter " + param.name));
    } else if (param.type == T::f32) {
        parse_number<float>(param.value, "parameter " + param.name);
    } else {
        parse_number<double>(param.value, "parameter " + param.name);
    }
}

std::vector<std::string> kernel_table_path(const std::string& kernel_id, const char* field) {
    return {NPUCustomOp::KERNELS_RT_INFO_KEY, kernel_id, field};
}

constexpr const char* BASE64_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

}  // namespace

NPUCustomOp::NPUCustomOp(const OutputVector& inputs, Attributes attributes)
    : Op(inputs),
      m_attributes(std::move(attributes)) {
    constructor_validate_and_infer_types();
}

std::shared_ptr<Node> NPUCustomOp::clone_with_new_inputs(const OutputVector& new_args) const {
    return std::make_shared<NPUCustomOp>(new_args, m_attributes);
}

bool NPUCustomOp::visit_attributes(AttributeVisitor& visitor) {
    // Structured attributes are stored as text in the IR; decode them back after the visit, which makes the same code
    // work for both serializing and deserializing visitors.
    auto params = encode_params(m_attributes.params);
    auto outputs = encode_outputs(m_attributes.outputs);

    visitor.on_attribute("schema_version", m_schema_version);
    visitor.on_attribute("kernel_id", m_attributes.kernel_id);
    visitor.on_attribute("original_type", m_attributes.original_type);
    visitor.on_attribute("params", params);
    visitor.on_attribute("outputs", outputs);

    m_attributes.params = decode_params(params);
    m_attributes.outputs = decode_outputs(outputs);
    return true;
}

void NPUCustomOp::validate_and_infer_types() {
    NODE_VALIDATION_CHECK(this,
                          m_schema_version == SCHEMA_VERSION,
                          "Unsupported NPUCustomOp schema version ",
                          m_schema_version,
                          ", expected ",
                          SCHEMA_VERSION);
    NODE_VALIDATION_CHECK(this, !m_attributes.kernel_id.empty(), "NPUCustomOp requires a kernel_id");
    NODE_VALIDATION_CHECK(this, !m_attributes.outputs.empty(), "NPUCustomOp '", m_attributes.kernel_id,
                          "' has no outputs");

    set_output_size(m_attributes.outputs.size());
    for (size_t i = 0; i < m_attributes.outputs.size(); ++i) {
        const auto& output = m_attributes.outputs[i];
        set_output_type(i, output.type, output.shape);
    }
}

const NPUCustomOp::Attributes& NPUCustomOp::get_attributes() const {
    return m_attributes;
}

void NPUCustomOp::set_kernel_resources(ov::Model& model,
                                       const std::string& kernel_id,
                                       const KernelResources& resources) {
    OPENVINO_ASSERT(!kernel_id.empty(), "NPUCustomOp: empty kernel id");
    model.set_rt_info(resources.config, kernel_table_path(kernel_id, "config"));
    model.set_rt_info(resources.platform, kernel_table_path(kernel_id, "platform"));
    model.set_rt_info(encode_base64(resources.elf), kernel_table_path(kernel_id, "elf"));
}

bool NPUCustomOp::has_kernel_resources(const ov::Model& model, const std::string& kernel_id) {
    return model.has_rt_info(kernel_table_path(kernel_id, "elf"));
}

NPUCustomOp::KernelResources NPUCustomOp::get_kernel_resources(const ov::Model& model, const std::string& kernel_id) {
    OPENVINO_ASSERT(has_kernel_resources(model, kernel_id),
                    "NPUCustomOp: the model has no kernel resources for '",
                    kernel_id,
                    "' (model runtime info ",
                    KERNELS_RT_INFO_KEY,
                    ")");
    KernelResources resources;
    resources.config = model.get_rt_info<std::string>(kernel_table_path(kernel_id, "config"));
    resources.platform = model.get_rt_info<std::string>(kernel_table_path(kernel_id, "platform"));
    resources.elf = decode_base64(model.get_rt_info<std::string>(kernel_table_path(kernel_id, "elf")));
    return resources;
}

std::string NPUCustomOp::to_string(ParamType type) {
    for (const auto& [value, name] : PARAM_TYPE_NAMES) {
        if (value == type) {
            return name;
        }
    }
    OPENVINO_THROW("NPUCustomOp: unknown parameter type");
}

NPUCustomOp::ParamType NPUCustomOp::param_type_from_string(const std::string& type) {
    for (const auto& [value, name] : PARAM_TYPE_NAMES) {
        if (type == name) {
            return value;
        }
    }
    OPENVINO_THROW("NPUCustomOp: unknown parameter type '", type, "'");
}

bool NPUCustomOp::get_bool(const Param& param) {
    OPENVINO_ASSERT(param.type == ParamType::boolean, "NPUCustomOp: parameter '", param.name, "' is not a boolean");
    return param.value == "true";
}

int64_t NPUCustomOp::get_int(const Param& param) {
    OPENVINO_ASSERT(is_signed(param.type), "NPUCustomOp: parameter '", param.name, "' is not a signed integer");
    return parse_number<int64_t>(param.value, "parameter " + param.name);
}

uint64_t NPUCustomOp::get_uint(const Param& param) {
    OPENVINO_ASSERT(is_unsigned(param.type), "NPUCustomOp: parameter '", param.name, "' is not an unsigned integer");
    return parse_number<uint64_t>(param.value, "parameter " + param.name);
}

double NPUCustomOp::get_float(const Param& param) {
    OPENVINO_ASSERT(is_floating(param.type), "NPUCustomOp: parameter '", param.name, "' is not a floating point");
    if (param.type == ParamType::f32) {
        return parse_number<float>(param.value, "parameter " + param.name);
    }
    return parse_number<double>(param.value, "parameter " + param.name);
}

NPUCustomOp::Param NPUCustomOp::make_param(const std::string& name, bool value) {
    return {name, ParamType::boolean, value ? "true" : "false"};
}

NPUCustomOp::Param NPUCustomOp::make_param(const std::string& name, ParamType type, int64_t value) {
    OPENVINO_ASSERT(is_signed(type), "NPUCustomOp: ", to_string(type), " is not a signed integer type");
    check_int_range(type, value);
    return {name, type, format_number(value)};
}

NPUCustomOp::Param NPUCustomOp::make_param(const std::string& name, ParamType type, uint64_t value) {
    OPENVINO_ASSERT(is_unsigned(type), "NPUCustomOp: ", to_string(type), " is not an unsigned integer type");
    check_uint_range(type, value);
    return {name, type, format_number(value)};
}

NPUCustomOp::Param NPUCustomOp::make_param(const std::string& name, float value) {
    return {name, ParamType::f32, format_number(value)};
}

NPUCustomOp::Param NPUCustomOp::make_param(const std::string& name, double value) {
    return {name, ParamType::f64, format_number(value)};
}

std::string NPUCustomOp::encode_params(const std::vector<Param>& params) {
    std::string text;
    for (const auto& param : params) {
        OPENVINO_ASSERT(is_valid_param_name(param.name), "NPUCustomOp: invalid parameter name '", param.name, "'");
        validate_value(param);
        if (!text.empty()) {
            text += ITEM_SEPARATOR;
        }
        text += param.name + FIELD_SEPARATOR + to_string(param.type) + FIELD_SEPARATOR + param.value;
    }
    return text;
}

std::vector<NPUCustomOp::Param> NPUCustomOp::decode_params(const std::string& text) {
    std::vector<Param> params;
    for (const auto& item : split(text, ITEM_SEPARATOR)) {
        const auto fields = split(item, FIELD_SEPARATOR);
        OPENVINO_ASSERT(fields.size() == 3, "NPUCustomOp: malformed parameter '", item, "'");
        Param param{fields[0], param_type_from_string(fields[1]), fields[2]};
        OPENVINO_ASSERT(is_valid_param_name(param.name), "NPUCustomOp: invalid parameter name '", param.name, "'");
        validate_value(param);
        params.push_back(std::move(param));
    }
    return params;
}

std::string NPUCustomOp::encode_outputs(const std::vector<Output>& outputs) {
    std::string text;
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (i != 0) {
            text += ITEM_SEPARATOR;
        }
        text += outputs[i].type.get_type_name() + FIELD_SEPARATOR;
        for (size_t d = 0; d < outputs[i].shape.size(); ++d) {
            if (d != 0) {
                text += DIM_SEPARATOR;
            }
            text += format_number(static_cast<uint64_t>(outputs[i].shape[d]));
        }
    }
    return text;
}

std::vector<NPUCustomOp::Output> NPUCustomOp::decode_outputs(const std::string& text) {
    std::vector<Output> outputs;
    for (const auto& item : split(text, ITEM_SEPARATOR)) {
        const auto fields = split(item, FIELD_SEPARATOR);
        OPENVINO_ASSERT(fields.size() == 2, "NPUCustomOp: malformed output '", item, "'");
        Output output{ov::element::Type(fields[0]), {}};
        OPENVINO_ASSERT(output.type.is_static(),
                        "NPUCustomOp: invalid output element type '",
                        fields[0],
                        "'");
        for (const auto& dim : split(fields[1], DIM_SEPARATOR)) {
            output.shape.push_back(static_cast<size_t>(parse_number<uint64_t>(dim, "output dimension")));
        }
        outputs.push_back(std::move(output));
    }
    return outputs;
}

std::string NPUCustomOp::encode_base64(const std::vector<uint8_t>& data) {
    std::string text;
    text.reserve((data.size() + 2) / 3 * 4);
    for (size_t i = 0; i < data.size(); i += 3) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = i + 1 < data.size() ? data[i + 1] : 0;
        const uint32_t b2 = i + 2 < data.size() ? data[i + 2] : 0;
        const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        text += BASE64_ALPHABET[(triple >> 18) & 0x3F];
        text += BASE64_ALPHABET[(triple >> 12) & 0x3F];
        text += i + 1 < data.size() ? BASE64_ALPHABET[(triple >> 6) & 0x3F] : '=';
        text += i + 2 < data.size() ? BASE64_ALPHABET[triple & 0x3F] : '=';
    }
    return text;
}

std::vector<uint8_t> NPUCustomOp::decode_base64(const std::string& text) {
    OPENVINO_ASSERT(text.size() % 4 == 0, "NPUCustomOp: invalid base64 length");
    const auto decode_char = [](char c) -> uint32_t {
        if (c >= 'A' && c <= 'Z') {
            return c - 'A';
        }
        if (c >= 'a' && c <= 'z') {
            return c - 'a' + 26;
        }
        if (c >= '0' && c <= '9') {
            return c - '0' + 52;
        }
        if (c == '+') {
            return 62;
        }
        if (c == '/') {
            return 63;
        }
        OPENVINO_THROW("NPUCustomOp: invalid base64 character");
    };

    std::vector<uint8_t> data;
    data.reserve(text.size() / 4 * 3);
    for (size_t i = 0; i < text.size(); i += 4) {
        const bool pad2 = text[i + 2] == '=';
        const bool pad3 = text[i + 3] == '=';
        OPENVINO_ASSERT(!pad2 || pad3, "NPUCustomOp: invalid base64 padding");
        OPENVINO_ASSERT(!pad3 || i + 4 == text.size(), "NPUCustomOp: invalid base64 padding");
        const uint32_t triple = (decode_char(text[i]) << 18) | (decode_char(text[i + 1]) << 12) |
                                (pad2 ? 0 : decode_char(text[i + 2]) << 6) | (pad3 ? 0 : decode_char(text[i + 3]));
        data.push_back(static_cast<uint8_t>((triple >> 16) & 0xFF));
        if (!pad2) {
            data.push_back(static_cast<uint8_t>((triple >> 8) & 0xFF));
        }
        if (!pad3) {
            data.push_back(static_cast<uint8_t>(triple & 0xFF));
        }
    }
    return data;
}

}  // namespace ov::intel_npu::op
