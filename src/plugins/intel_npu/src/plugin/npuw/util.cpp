// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "util.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <climits>
#include <cmath>
#include <intel_npu/config/config.hpp>
#include <iomanip>
#include <openvino/core/parallel.hpp>
#include <openvino/core/type/bfloat16.hpp>
#include <openvino/core/type/float16.hpp>
#include <openvino/core/type/nf4.hpp>
#include <regex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "llm_lora_states.hpp"
#include "logging.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/runtime/make_tensor.hpp"  // get_tensor_impl
#include "util_xarch.hpp"

bool ov::npuw::util::is_set(const std::size_t sub_idx,
                            const std::string& opt,
                            const std::size_t real_idx,
                            const std::size_t end_idx) {
    if (opt.empty() || opt == "NO") {
        return false;
    }
    if (opt == "YES") {
        return true;
    }

    if (opt == "MIN") {
        return sub_idx == real_idx;
    }

    std::string str(opt);
    std::size_t last_pos = str.find("last");
    if (last_pos != std::string::npos) {
        str.erase(last_pos, 4);
        if (end_idx != SIZE_MAX && sub_idx == end_idx - 1) {
            return true;
        }
    }

    std::vector<std::size_t> sub_inds{};
    sub_inds = ::intel_npu::OptionParser<std::vector<std::size_t>>::parse(str);
    if (std::find(sub_inds.begin(), sub_inds.end(), sub_idx) != sub_inds.end()) {
        return true;
    }
    return false;
}

ov::npuw::util::DynamicQuantStorageTypes ov::npuw::util::resolve_dynamic_quant_storage_types(
    DynamicQuantDecomposeMode decompose_mode,
    bool is_symmetric,
    const ov::element::Type& quant_dt,
    const ov::element::Type& scale_dt) {
    DynamicQuantStorageTypes resolved;
    resolved.quantized_data_type = quant_dt;
    resolved.zero_point_type = is_symmetric ? ov::element::dynamic : quant_dt;
    resolved.scale_type = scale_dt;

    if (!is_symmetric && decompose_mode == DynamicQuantDecomposeMode::CompilerPatternI8 &&
        quant_dt == ov::element::i8) {
        resolved.quantized_data_type = ov::element::u8;
        resolved.zero_point_type = ov::element::u8;
    }

    return resolved;
}

namespace {
inline uint8_t hi4(uint8_t x) {
    return x >> 4;
}

inline uint8_t lo4(uint8_t x) {
    return x & 0xF;
}

void unpack_nf4f16(const ov::SoPtr<ov::ITensor>& from,
                   const ov::SoPtr<ov::ITensor>& scale,
                   const ov::SoPtr<ov::ITensor>& to,
                   const ov::npuw::util::UnpackOptions& unpack_options) {
    auto from_shape = from->get_shape();
    auto scale_shape = scale->get_shape();

    NPUW_ASSERT(from->is_continuous());
    NPUW_ASSERT(to->is_continuous());
    NPUW_ASSERT(scale->is_continuous());
    NPUW_ASSERT(from->get_size() == to->get_size());
    NPUW_ASSERT(from_shape[0] == scale_shape[0]);

    const auto* from_ptr = static_cast<const uint8_t*>(from->data());
    const auto* scale_ptr = scale->data<ov::float16>();
    auto* to_ptr = to->data<ov::float16>();

    const auto size = from->get_size();
    ov::parallel_for(size / 2, [&](size_t idx) {
        const uint8_t nf4_2xval = from_ptr[idx];
        const float low_scale = scale_ptr[(idx * 2) / from_shape[1]];
        const float high_scale = scale_ptr[(idx * 2 + 1) / from_shape[1]];
        to_ptr[idx * 2] = ov::ConvertNF4::dequantize(lo4(nf4_2xval)) * low_scale;
        to_ptr[idx * 2 + 1] = ov::ConvertNF4::dequantize(hi4(nf4_2xval)) * high_scale;
    });
    if (size % 2 != 0) {
        const float low_scale = scale_ptr[size - 1 / from_shape[1]];
        to_ptr[size - 1] = ov::ConvertNF4::dequantize(lo4(from_ptr[size / 2 + 1])) * low_scale;
    }
}

void unpack_nf4f16(const ov::SoPtr<ov::ITensor>& from,
                   const ov::SoPtr<ov::ITensor>& to,
                   const ov::npuw::util::UnpackOptions& unpack_options) {
    NPUW_ASSERT(from->is_continuous());
    NPUW_ASSERT(to->is_continuous());
    NPUW_ASSERT(from->get_size() == to->get_size());

    const auto* from_ptr = static_cast<const uint8_t*>(from->data());
    auto* to_ptr = to->data<ov::float16>();

    const auto size = from->get_size();
    ov::parallel_for(size / 2, [&](size_t idx) {
        const uint8_t nf4_2xval = from_ptr[idx];
        to_ptr[idx * 2] = ov::ConvertNF4::dequantize(lo4(nf4_2xval));
        to_ptr[idx * 2 + 1] = ov::ConvertNF4::dequantize(hi4(nf4_2xval));
    });
    if (size % 2 != 0) {
        to_ptr[size - 1] = ov::ConvertNF4::dequantize(lo4(from_ptr[size / 2 + 1]));
    }
}

void unpack_f16f16(const ov::SoPtr<ov::ITensor>& from,
                   const ov::SoPtr<ov::ITensor>& scale,
                   const ov::SoPtr<ov::ITensor>& to,
                   const ov::npuw::util::UnpackOptions& unpack_options) {
    auto from_shape = from->get_shape();
    auto scale_shape = scale->get_shape();

    NPUW_ASSERT(from->is_continuous());
    NPUW_ASSERT(to->is_continuous());
    NPUW_ASSERT(scale->is_continuous());
    NPUW_ASSERT(from->get_size() == to->get_size());
    NPUW_ASSERT(from_shape[0] == scale_shape[0]);
    NPUW_ASSERT(scale_shape[1] == 1);
    NPUW_ASSERT(from->get_element_type() == ov::element::f16);
    NPUW_ASSERT(scale->get_element_type() == ov::element::f16);
    NPUW_ASSERT(to->get_element_type() == ov::element::f16);

    const auto* from_ptr = from->data<ov::float16>();
    const auto* scale_ptr = scale->data<ov::float16>();
    auto* to_ptr = to->data<ov::float16>();
    const auto size = to->get_size();

    ov::parallel_for(size, [&](size_t idx) {
        to_ptr[idx] = from_ptr[idx] * scale_ptr[idx / from_shape[1]];
    });
}

}  // namespace

ov::Tensor ov::npuw::util::tensor_from_const(const std::shared_ptr<ov::Node>& node) {
    NPUW_ASSERT(ov::op::util::is_constant(node));
    NPUW_ASSERT(node->outputs().size() == 1);
    const auto port = node->output(0);
    auto cnst_node = ov::as_type_ptr<ov::op::v0::Constant>(node);
    return ov::Tensor(port.get_element_type(), port.get_shape(), const_cast<void*>(cnst_node->get_data_ptr()));
}

ov::Tensor ov::npuw::util::copy_tensor_from_const(const std::shared_ptr<ov::Node>& node) {
    NPUW_ASSERT(ov::op::util::is_constant(node));
    NPUW_ASSERT(node->outputs().size() == 1);
    const auto port = node->output(0);
    auto cnst_node = ov::as_type_ptr<ov::op::v0::Constant>(node);
    auto tensor = ov::Tensor(port.get_element_type(), port.get_shape());
    std::memcpy(tensor.data(), cnst_node->get_data_ptr(), cnst_node->get_byte_size());
    return tensor;
}

bool ov::npuw::util::starts_with(const std::string& str, const std::string& prefix) {
    return str.substr(0, prefix.size()) == prefix;
}

bool ov::npuw::util::contains_ignore_case(const std::string& str, const std::string& substr) {
    auto it = std::search(str.begin(), str.end(), substr.begin(), substr.end(), [](unsigned char a, unsigned char b) {
        return std::tolower(a) == std::tolower(b);
    });
    return it != str.end();
}

std::optional<int64_t> ov::npuw::util::parse_positive_int_env_var(const std::string& str) {
    if (str.empty()) {
        return std::nullopt;
    }
    int64_t parsed = 0;
    const auto* begin = str.data();
    const auto* end = str.data() + str.size();
    const auto result = std::from_chars(begin, end, parsed);
    if (result.ec != std::errc() || result.ptr != end || parsed <= 0) {
        return std::nullopt;
    }
    return parsed;
}

std::shared_ptr<ov::op::v0::Parameter> ov::npuw::util::trace_back_to_parameter(std::shared_ptr<ov::Node> node) {
    while (node && !ov::is_type<ov::op::v0::Parameter>(node)) {
        if (node->get_input_size() != 1) {
            return nullptr;
        }
        node = node->input_value(0).get_node_shared_ptr();
    }
    return ov::as_type_ptr<ov::op::v0::Parameter>(node);
}

namespace {
bool is_lossless_integral_convert(const ov::element::Type& src, const ov::element::Type& dst) {
    if (!src.is_integral_number() || !dst.is_integral_number()) {
        return false;
    }
    if (src == dst) {
        return true;
    }
    if (src.is_signed() == dst.is_signed()) {
        return dst.bitwidth() >= src.bitwidth();
    }
    // Unsigned -> signed is lossless only when strictly wider; signed -> unsigned can wrap negatives.
    return !src.is_signed() && dst.is_signed() && dst.bitwidth() > src.bitwidth();
}

bool is_singleton_1d_shape(const ov::PartialShape& shape, std::optional<int64_t> expected_elements) {
    if (!shape.is_static()) {
        return false;
    }
    const auto static_shape = shape.get_shape();
    size_t non_unit_dims = 0;
    for (const auto d : static_shape) {
        if (d != 1) {
            ++non_unit_dims;
        }
    }
    if (non_unit_dims > 1) {
        return false;
    }
    if (expected_elements.has_value()) {
        return static_cast<int64_t>(ov::shape_size(static_shape)) == *expected_elements;
    }
    return true;
}
}  // namespace

std::shared_ptr<ov::op::v0::Parameter> ov::npuw::util::trace_back_length_parameter(
    std::shared_ptr<ov::Node> node,
    std::optional<int64_t> expected_elements) {
    bool saw_shape_view = false;
    while (node && !ov::is_type<ov::op::v0::Parameter>(node)) {
        if (auto cvt = ov::as_type_ptr<ov::op::v0::Convert>(node)) {
            if (!is_lossless_integral_convert(cvt->get_input_element_type(0), cvt->get_destination_type())) {
                return nullptr;
            }
            node = cvt->input_value(0).get_node_shared_ptr();
            continue;
        }
        const bool is_shape_view =
            ov::is_type_any_of<ov::op::v1::Reshape, ov::op::v0::Unsqueeze, ov::op::v0::Squeeze, ov::op::v15::Squeeze>(
                node);
        if (!is_shape_view) {
            return nullptr;
        }
        for (size_t i = 1; i < node->get_input_size(); ++i) {
            if (!ov::op::util::is_constant(node->input_value(i).get_node_shared_ptr())) {
                return nullptr;
            }
        }
        saw_shape_view = true;
        node = node->input_value(0).get_node_shared_ptr();
    }
    auto param = ov::as_type_ptr<ov::op::v0::Parameter>(node);
    if (!param) {
        return nullptr;
    }
    if (!param->get_element_type().is_integral_number()) {
        return nullptr;
    }
    if (saw_shape_view && !is_singleton_1d_shape(param->get_partial_shape(), expected_elements)) {
        return nullptr;
    }
    if (expected_elements.has_value() && param->get_partial_shape().is_static() &&
        static_cast<int64_t>(ov::shape_size(param->get_shape())) != *expected_elements) {
        return nullptr;
    }
    return param;
}

std::shared_ptr<ov::op::v0::Result> ov::npuw::util::trace_forward_to_result(const ov::Output<ov::Node>& output) {
    ov::Output<ov::Node> current = output;
    while (true) {
        const auto& targets = current.get_target_inputs();
        if (targets.empty()) {
            return nullptr;
        }
        // Prefer a direct Result sink even when sibling consumers (e.g. ShapeOf) also read this output.
        std::shared_ptr<ov::op::v0::Result> direct_result;
        for (const auto& target : targets) {
            if (auto result = ov::as_type_ptr<ov::op::v0::Result>(target.get_node()->shared_from_this())) {
                if (direct_result) {
                    return nullptr;
                }
                direct_result = std::move(result);
            }
        }
        if (direct_result) {
            return direct_result;
        }
        if (targets.size() != 1) {
            return nullptr;
        }
        auto node = targets.begin()->get_node()->shared_from_this();
        if (node->get_output_size() != 1) {
            return nullptr;
        }
        current = node->output(0);
    }
}

bool ov::npuw::util::reaches(const ov::Node* start, const ov::Node* target) {
    std::unordered_set<const ov::Node*> visited;
    std::vector<const ov::Node*> stack{start};
    while (!stack.empty()) {
        const auto* node = stack.back();
        stack.pop_back();
        if (node == target) {
            return true;
        }
        if (!visited.insert(node).second) {
            continue;
        }
        for (const auto& output : node->outputs()) {
            for (const auto& input : output.get_target_inputs()) {
                stack.push_back(input.get_node());
            }
        }
    }
    return false;
}

std::unordered_set<int64_t> ov::npuw::util::parse_layer_index_list(const std::string& text) {
    std::unordered_set<int64_t> result;
    static const std::regex kNumberRe(R"(-?\d+)");
    for (auto it = std::sregex_iterator(text.begin(), text.end(), kNumberRe), end = std::sregex_iterator(); it != end;
         ++it) {
        result.insert(std::stoll(it->str()));
    }
    return result;
}

std::unordered_set<std::string> ov::npuw::util::mutable_properties(
    const std::vector<ov::PropertyName>& supported_properties) {
    std::unordered_set<std::string> result;
    for (const auto& p : supported_properties) {
        if (p.is_mutable()) {
            result.insert(p);
        }
    }
    return result;
}

std::optional<size_t> ov::npuw::util::find_single_dynamic_axis(const ov::PartialShape& shape) {
    if (shape.rank().is_dynamic()) {
        return std::nullopt;
    }
    std::optional<size_t> dynamic_axis;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i].is_dynamic()) {
            if (dynamic_axis.has_value()) {
                return std::nullopt;  // more than one dynamic axis -- ambiguous
            }
            dynamic_axis = i;
        }
    }
    return dynamic_axis;
}

bool ov::npuw::util::is_supported_kv_cache_capacity_axis(size_t axis, size_t rank) {
    return rank == 4 && (axis == 2 || axis == 3);
}

bool ov::npuw::util::reset_gqa_present_kv_to_auto(const std::shared_ptr<ov::Model>& model) {
    using ov::op::internal::GroupQueryAttention;
    using ov::op::internal::GroupQueryAttentionPresentKV;
    bool changed = false;
    for (const auto& op : model->get_ops()) {
        const auto gqa = ov::as_type_ptr<GroupQueryAttention>(op);
        if (gqa && gqa->get_present_kv() != GroupQueryAttentionPresentKV::AUTO) {
            gqa->set_present_kv(GroupQueryAttentionPresentKV::AUTO);
            changed = true;
        }
    }
    if (changed) {
        model->validate_nodes_and_infer_types();
    }
    return changed;
}

bool ov::npuw::util::is_supported_position_ids_input(const ov::Output<const ov::Node>& p) {
    const auto& shape = p.get_shape();
    return p.get_node()->get_friendly_name() == "position_ids" &&
           (shape.size() == 1 || (shape.size() == 2 && shape[0] == 1) || (shape.size() == 3 && shape[1] == 1));
}

std::string ov::npuw::util::fmt(std::size_t number, std::size_t total) {
    std::size_t regs = 1;
    while (total /= 10) {
        regs++;
    }
    std::stringstream ss;
    ss << std::setfill('0') << std::setw(regs) << number;
    return ss.str();
}

std::string ov::npuw::util::merge_compilation_mode_params(const std::string& defaults, const std::string& overrides) {
    // Keys whose value is a comma-separated list that must be extended rather than replaced.
    static const std::unordered_set<std::string> list_keys = {"compute-layers-with-higher-precision"};

    const auto append_list_values = [](std::string& param, const std::string& extra_values) {
        std::unordered_set<std::string> existing;
        std::istringstream current(param.substr(param.find('=') + 1));
        for (std::string item; std::getline(current, item, ',');) {
            existing.insert(item);
        }
        std::istringstream extra(extra_values);
        for (std::string item; std::getline(extra, item, ',');) {
            if (!item.empty() && existing.insert(item).second) {
                param += (param.back() == '=' ? "" : ",") + item;
            }
        }
    };

    std::vector<std::string> params;
    std::unordered_map<std::string, size_t> param_indices;

    const auto add_params = [&](const std::string& value, bool replace_existing) {
        std::istringstream stream(value);
        std::string param;
        while (stream >> param) {
            const auto separator = param.find('=');
            const auto key = param.substr(0, separator);
            const auto [it, inserted] = param_indices.emplace(key, params.size());
            if (inserted) {
                params.push_back(std::move(param));
            } else if (replace_existing) {
                if (separator != std::string::npos && list_keys.count(key) &&
                    params[it->second].find('=') != std::string::npos) {
                    append_list_values(params[it->second], param.substr(separator + 1));
                } else {
                    params[it->second] = std::move(param);
                }
            }
        }
    };

    add_params(defaults, false);
    add_params(overrides, true);

    std::ostringstream result;
    for (size_t i = 0; i < params.size(); ++i) {
        if (i != 0) {
            result << ' ';
        }
        result << params[i];
    }
    return result.str();
}

void ov::npuw::util::unpack(const ov::SoPtr<ov::ITensor>& from,
                            const ov::SoPtr<ov::ITensor>& to,
                            const UnpackOptions& unpack_options) {
    // This is in fact a weight decompression procedure
    auto type_from = from->get_element_type();
    auto type_to = to->get_element_type();

    // FIXME: Move under common switch when XARCH::unpack is implemented
    if (type_from == ov::element::nf4 && type_to == ov::element::f16) {
        unpack_nf4f16(from, to, unpack_options);
        return;
    }

    namespace ove = ov::element;
#define CAST(x)    static_cast<int>((x).operator ove::Type_t())
#define PAIR(f, t) (CAST(f) << 16 | CAST(t))
#define HNDL(f, t)                                                      \
    case PAIR(ove::f, ove::t):                                          \
        ov::npuw::util::XARCH::unpack_##f##t(from, to, unpack_options); \
        break;
    switch (PAIR(type_from, type_to)) {
        HNDL(i4, i8);
        HNDL(i4, f16);
        HNDL(u4, i8);
        HNDL(u4, f16);
        HNDL(u4, f32);
        HNDL(i8, f16);
    default:
        OPENVINO_THROW("Unknown unpack combination ", type_from, " -> ", type_to);
    }
#undef HNDL
#undef PAIR
#undef CAST
}

void ov::npuw::util::unpack(const ov::SoPtr<ov::ITensor>& from,
                            const ov::SoPtr<ov::ITensor>& scale,
                            const ov::SoPtr<ov::ITensor>& to,
                            const UnpackOptions& unpack_options) {
    // This is in fact a weight decompression procedure
    const auto type_from = from->get_element_type();
    const auto type_to = to->get_element_type();
    NPUW_ASSERT(type_to == ov::element::f16);

    const auto& from_shape = from->get_shape();
    const auto& scale_shape = scale->get_shape();

    if (type_from == ov::element::i4) {
        if (from_shape.size() == 3) {
            if (scale_shape[2] == from_shape[2]) {
                ov::npuw::util::XARCH::unpack_i4f16_z(from, scale, to, unpack_options);
            } else {
                ov::npuw::util::XARCH::unpack_i4f16_scale(from, scale, to, unpack_options);
            }
        } else {
            NPUW_ASSERT(from_shape.size() == 2);
            ov::npuw::util::XARCH::unpack_i4f16_scale(from, scale, to, unpack_options);
        }
    } else if (type_from == ov::element::i8) {
        ov::npuw::util::XARCH::unpack_i8f16_scale(from, scale, to, unpack_options);
    } else if (type_from == ov::element::nf4) {
        unpack_nf4f16(from, scale, to, unpack_options);
    } else if (type_from == ov::element::f8e4m3 || type_from == ov::element::f8e5m2 ||
               type_from == ov::element::f8e8m0) {
        ov::npuw::util::XARCH::unpack_f8f16_scale(from, scale, to, unpack_options);
    } else if (type_from == ov::element::f16) {
        // FIXME: Implement XARCH::unpack
        unpack_f16f16(from, scale, to, unpack_options);
    } else {
        NPUW_ASSERT(false && "Unsupported combination");
    }
}

namespace {

// Weights [rows, groups, group_size] (u2), zero points and scales [rows, groups, 1] (u2, f16), LSB-first packing
void unpack_u2f16_group_zp(const ov::SoPtr<ov::ITensor>& from,
                           const ov::SoPtr<ov::ITensor>& zerop,
                           const ov::SoPtr<ov::ITensor>& scale,
                           const ov::SoPtr<ov::ITensor>& to) {
    NPUW_ASSERT(from->is_continuous() && zerop->is_continuous() && scale->is_continuous() && to->is_continuous());
    NPUW_ASSERT(to->get_size() == from->get_size());

    const auto& shape = from->get_shape();
    const std::size_t groups = shape[1];
    const std::size_t group_size = shape[2];

    const auto* weights = static_cast<const uint8_t*>(from->data());
    const auto* zero_points = static_cast<const uint8_t*>(zerop->data());
    const auto* scales = static_cast<const ov::float16*>(scale->data());
    auto* result = static_cast<ov::float16*>(to->data());

    const auto get_u2 = [](const uint8_t* packed, const std::size_t idx) {
        return static_cast<float>((packed[idx / 4] >> (2 * (idx % 4))) & 0x3);
    };
    ov::parallel_for(shape[0] * groups, [&](const std::size_t group_idx) {
        const float zero_point = get_u2(zero_points, group_idx);
        const float group_scale = static_cast<float>(scales[group_idx]);
        for (std::size_t k = 0; k < group_size; ++k) {
            const std::size_t idx = group_idx * group_size + k;
            result[idx] = ov::float16((get_u2(weights, idx) - zero_point) * group_scale);
        }
    });
}

}  // namespace

void ov::npuw::util::unpack(const ov::SoPtr<ov::ITensor>& from,
                            const ov::SoPtr<ov::ITensor>& zerop,
                            const ov::SoPtr<ov::ITensor>& scale,
                            const ov::SoPtr<ov::ITensor>& to,
                            const UnpackOptions& unpack_options) {
    const auto type_from = from->get_element_type();
    const auto type_zerop = zerop->get_element_type();
    const auto type_scale = scale->get_element_type();
    const auto type_to = to->get_element_type();

    if (type_from == ov::element::u4) {
        NPUW_ASSERT(type_zerop == ov::element::u4 || type_zerop == ov::element::f16 || type_zerop == ov::element::f32);
        NPUW_ASSERT(type_scale == ov::element::f16 || type_scale == ov::element::f32);
        NPUW_ASSERT(type_to == ov::element::f16);
    } else if (type_from == ov::element::u2) {
        NPUW_ASSERT(type_zerop == type_from);
        NPUW_ASSERT(type_scale == ov::element::f16);
        NPUW_ASSERT(type_to == ov::element::f16);
    } else if (type_from == ov::element::u8) {
        NPUW_ASSERT(type_zerop == type_from);
        NPUW_ASSERT(type_scale == ov::element::f16);
        NPUW_ASSERT(type_to == ov::element::f16);
    } else if (type_from == ov::element::i8) {
        NPUW_ASSERT(type_zerop == type_from);
        NPUW_ASSERT(type_scale == ov::element::f16 || type_scale == ov::element::f32);
        NPUW_ASSERT(type_to == ov::element::f16);
    } else {
        NPUW_ASSERT(false && "Unsupported combination");
    }

    // This function determines the appropriate unpacking strategy for tensor multiplication
    // based on the 'scale' shape and 'from' shape.
    // Example tensors -> (scale.*from):
    // unpack_u4f16:
    //     - [4096, 1].*[4096, 4096]
    //     - [11008, 1].*[11008, 4096]
    //     - [4096, 32, 1].*[4096, 32, 128]
    // unpack_u4f16_z:
    //     - [32, 1, 4096].*[32, 128, 4096]
    //     - [32, 1, 11008].*[32, 128, 11008]
    //     - [86, 1, 4096].*[86, 128, 4096]
    // unpack_u4f16_asymm_zp:
    //     - [256, 16, 1].*[256, 16, 128]
    //     - [2048, 16, 1].*[2048, 16, 128]
    //     - [5632, 16, 1].*[5632, 16, 128]
    //      Zero Point Shapes: [256, 16, 1], [2048, 16, 1], [5632, 16, 1]
    // Unsupported Case for scale tensor:
    //     - [s1, 1, s2, 1, s3]

    const auto& from_shape = from->get_shape();
    const auto& scale_shape = scale->get_shape();
    const auto& zerop_shape = zerop->get_shape();

    if (type_from == ov::element::u4) {
        if (scale_shape.size() == 3 && scale_shape[0] == from_shape[0] && scale_shape[1] == 1 &&
            scale_shape[2] == from_shape[2]) {
            ov::npuw::util::XARCH::unpack_u4f16_z(from, zerop, scale, to, unpack_options);
        } else if (scale_shape.size() == 3 && scale_shape[0] == from_shape[0] && scale_shape[1] == from_shape[1] &&
                   scale_shape[2] == 1) {
            if (zerop->get_size() == 1) {
                ov::npuw::util::XARCH::unpack_u4f16_scale_zp(from, zerop, scale, to, unpack_options);
            } else {
                ov::npuw::util::XARCH::unpack_u4f16_asymm_zp(from, zerop, scale, to, unpack_options);
            }
        } else if (scale_shape.size() == 2 && scale_shape[0] == from_shape[0] && scale_shape[1] == 1) {
            ov::npuw::util::XARCH::unpack_u4f16_scale_zp(from, zerop, scale, to, unpack_options);
        } else {
            NPUW_ASSERT(false);
        }
    } else if (type_from == ov::element::u2) {
        NPUW_ASSERT(from_shape.size() == 3 && scale_shape.size() == 3 && scale_shape == zerop_shape &&
                    scale_shape[0] == from_shape[0] && scale_shape[1] == from_shape[1] && scale_shape[2] == 1);
        unpack_u2f16_group_zp(from, zerop, scale, to);
    } else if (type_from == ov::element::u8 || type_from == ov::element::i8) {
        if (scale_shape.size() == 3 && scale_shape[1] == 1 && scale_shape[2] == 1) {
            // Special case for broadcasting vocab by 2 dimensions
            // FIXME: all this logic probably should be in some specific unpack or another util function
            const auto& from_strides = from->get_strides();
            const auto& zerop_strides = zerop->get_strides();
            const auto& scale_strides = scale->get_strides();
            ov::Tensor wraped_from(from->get_element_type(),
                                   ov::Shape{from_shape[0], from_shape[1] * from_shape[2]},
                                   from->data(),
                                   ov::Strides{from_strides[0], from_strides[2]});
            ov::Tensor wraped_zerop(zerop->get_element_type(),
                                    ov::Shape{zerop_shape[0], zerop_shape[1] * zerop_shape[2]},
                                    zerop->data(),
                                    ov::Strides{zerop_strides[0], zerop_strides[2]});
            ov::Tensor wraped_scale(scale->get_element_type(),
                                    ov::Shape{scale_shape[0], scale_shape[1] * scale_shape[2]},
                                    scale->data(),
                                    ov::Strides{scale_strides[0], scale_strides[2]});

            if (type_from == ov::element::u8) {
                ov::npuw::util::XARCH::unpack_u8f16(ov::get_tensor_impl(wraped_from),
                                                    ov::get_tensor_impl(wraped_zerop),
                                                    ov::get_tensor_impl(wraped_scale),
                                                    to,
                                                    unpack_options);
            } else {
                ov::npuw::util::XARCH::unpack_i8f16_zp(ov::get_tensor_impl(wraped_from),
                                                       ov::get_tensor_impl(wraped_zerop),
                                                       ov::get_tensor_impl(wraped_scale),
                                                       to,
                                                       unpack_options);
            }
        } else if (scale_shape.size() == 3 && scale_shape[0] == 1 && scale_shape[2] == 1) {
            // Special case for broadcasting vocab by 2 dimensions
            // FIXME: all this logic probably should be in some specific unpack or another util function
            ov::Tensor wraped_from(from->get_element_type(), ov::Shape{from_shape[1], from_shape[2]}, from->data());
            ov::Tensor wraped_zerop(zerop->get_element_type(),
                                    ov::Shape{zerop_shape[1], zerop_shape[2]},
                                    zerop->data());
            ov::Tensor wraped_scale(scale->get_element_type(),
                                    ov::Shape{scale_shape[1], scale_shape[2]},
                                    scale->data());

            if (type_from == ov::element::u8) {
                ov::npuw::util::XARCH::unpack_u8f16(ov::get_tensor_impl(wraped_from),
                                                    ov::get_tensor_impl(wraped_zerop),
                                                    ov::get_tensor_impl(wraped_scale),
                                                    to,
                                                    unpack_options);
            } else {
                ov::npuw::util::XARCH::unpack_i8f16_zp(ov::get_tensor_impl(wraped_from),
                                                       ov::get_tensor_impl(wraped_zerop),
                                                       ov::get_tensor_impl(wraped_scale),
                                                       to,
                                                       unpack_options);
            }
        } else if (scale_shape.size() == 2 && scale_shape[0] == from_shape[0] && scale_shape[1] == 1) {
            if (type_from == ov::element::u8) {
                ov::npuw::util::XARCH::unpack_u8f16(from, zerop, scale, to, unpack_options);
            } else {
                ov::npuw::util::XARCH::unpack_i8f16_zp(from, zerop, scale, to, unpack_options);
            }
        } else {
            NPUW_ASSERT(false);
        }
    }
}

void ov::npuw::util::subtract_128(const ov::SoPtr<ov::ITensor>& from, const ov::SoPtr<ov::ITensor>& to) {
    ov::npuw::util::XARCH::subtract_128(from, to);
}

void ov::npuw::util::gather(const ov::SoPtr<ov::ITensor>& src,
                            const ov::SoPtr<ov::ITensor>& idx,
                            const ov::SoPtr<ov::ITensor>& dst) {
    const auto src_type = src->get_element_type();
    const auto dst_type = dst->get_element_type();
    NPUW_ASSERT(idx->get_element_type() == ov::element::i64);
    NPUW_ASSERT(src_type == ov::element::f16 || src_type == ov::element::f32 || src_type == ov::element::f8e4m3 ||
                src_type == ov::element::f8e5m2 || src_type == ov::element::f8e8m0 || src_type == ov::element::i8 ||
                src_type == ov::element::u8);
    NPUW_ASSERT(src_type == dst_type);

    const auto& idx_shape = idx->get_shape();
    NPUW_ASSERT(idx_shape.size() == 2);
    NPUW_ASSERT(idx_shape[0] == 1);

    const auto& src_shape = src->get_shape();
    NPUW_ASSERT(src_shape.size() == 2);

    const auto& dst_shape = dst->get_shape();
    NPUW_ASSERT(dst_shape.size() == 3);
    NPUW_ASSERT(src_shape[1] == dst_shape[2]);
    NPUW_ASSERT(idx_shape[1] <= dst_shape[1]);

    const int64_t* pIdx = idx->data<int64_t>();
    const uint8_t* pSrc = static_cast<uint8_t*>(src->data());
    uint8_t* pDst = static_cast<uint8_t*>(dst->data());

    const auto num_rows = static_cast<int64_t>(src_shape[0]);
    NPUW_ASSERT(num_rows > 0);

    for (std::size_t r = 0; r < idx_shape[1]; r++) {
        // HostGather (see partitioning/patterns/opt.cpp) folds away both the Gather and
        // the Minimum(N-1, Maximum(-N, ids)) clamp guarding it, so reproduce both here:
        // saturate first, then apply Gather's negative-index semantics. The copy below
        // is raw pointer arithmetic, so no index may escape [0, N).
        auto srcRowIdx = std::clamp(pIdx[r], -num_rows, num_rows - 1);
        if (srcRowIdx < 0) {
            srcRowIdx += num_rows;
        }
        auto pSrcRow = pSrc + src_shape[1] * srcRowIdx * src_type.size();
        std::copy_n(pSrcRow, src_shape[1] * src_type.size(), pDst);
        pDst += dst_shape[2] * dst_type.size();
    }
}

void ov::npuw::util::gather_cb4(const ov::SoPtr<ov::ITensor>& src,
                                const ov::SoPtr<ov::ITensor>& idx,
                                const ov::SoPtr<ov::ITensor>& dst) {
    const auto src_type = src->get_element_type();
    const auto dst_type = dst->get_element_type();
    NPUW_ASSERT(idx->get_element_type() == ov::element::u4);
    NPUW_ASSERT(src_type == ov::element::f8e4m3 || src_type == ov::element::f8e5m2 || src_type == ov::element::f8e8m0);
    NPUW_ASSERT(dst_type == ov::element::f16);

    NPUW_ASSERT(idx->get_shape().size() == 2);
    NPUW_ASSERT(src->get_shape().size() == 1);
    NPUW_ASSERT(dst->get_shape().size() == 2);

    NPUW_ASSERT(dst->get_size() % 2 == 0);

    const uint8_t* pIdx = static_cast<uint8_t*>(idx->data());  // u4
    ov::float16* pDst = dst->data<ov::float16>();

    // FIXME: copypaste with a different type
    if (src_type == ov::element::f8e4m3) {
        const auto* pSrc = src->data<ov::float8_e4m3>();
        for (std::size_t i = 0; i < dst->get_size(); i += 2) {
            *(pDst + i) = static_cast<float>(pSrc[lo4(*pIdx)]);
            *(pDst + i + 1) = static_cast<float>(pSrc[hi4(*pIdx)]);
            pIdx++;
        }
    } else if (src_type == ov::element::f8e5m2) {
        const auto* pSrc = src->data<ov::float8_e5m2>();
        for (std::size_t i = 0; i < dst->get_size(); i += 2) {
            *(pDst + i) = static_cast<float>(pSrc[lo4(*pIdx)]);
            *(pDst + i + 1) = static_cast<float>(pSrc[hi4(*pIdx)]);
            pIdx++;
        }
    } else {
        const auto* pSrc = src->data<ov::float8_e8m0>();
        for (std::size_t i = 0; i < dst->get_size(); i += 2) {
            *(pDst + i) = static_cast<float>(pSrc[lo4(*pIdx)]);
            *(pDst + i + 1) = static_cast<float>(pSrc[hi4(*pIdx)]);
            pIdx++;
        }
    }
}

ov::SoPtr<ov::ITensor> ov::npuw::util::view(const ov::SoPtr<ov::ITensor>& src,
                                            const ov::npuw::util::View& from,
                                            const ov::npuw::util::View& to) {
    const auto type = src->get_element_type();
    NPUW_ASSERT(from.size() == to.size());

    // Bounds guard: from[d] <= to[d] <= shape[d] (prevents OOB views and unsigned wrap below).
    const auto& shape = src->get_shape();
    NPUW_ASSERT(from.size() == shape.size());
    for (std::size_t d = 0; d < from.size(); ++d) {
        NPUW_ASSERT(from[d] <= to[d] && to[d] <= shape[d]);
    }

    const auto num_dims = from.size();
    ov::Shape view_shape;
    for (auto d = 0u; d < num_dims; d++) {
        view_shape.push_back(to[d] - from[d]);
    }

    const auto& strides = src->get_strides();
    uint8_t* ptr = static_cast<uint8_t*>(src->data());

    // Sub-byte innermost dim is packed: its offset/extent must be byte aligned and its stride is not a byte step.
    const bool is_sub_byte = type.bitwidth() < CHAR_BIT;
    if (is_sub_byte && num_dims > 0) {
        NPUW_ASSERT(ov::util::can_compute_byte_strides(type, view_shape) &&
                    "Sub-byte view must span whole bytes in the innermost dimension");
        NPUW_ASSERT(ov::util::can_compute_byte_strides(type, ov::Shape{from.back()}) &&
                    "Sub-byte view must start at a byte boundary in the innermost dimension");
    }

    // Shift PTR according to the strides
    for (auto d = 0u; d < num_dims; d++) {
        if (is_sub_byte && d + 1 == num_dims) {
            ptr += ov::util::get_memory_size(type, from[d]);
        } else {
            ptr += strides[d] * from[d];
        }
    }

    ov::Tensor viewt(type, view_shape, ptr, strides);
    return ov::get_tensor_impl(viewt);
}

ov::SoPtr<ov::ITensor> ov::npuw::util::view(const ov::SoPtr<ov::ITensor>& src,
                                            std::size_t dim,
                                            std::size_t offset,
                                            std::size_t len) {
    const auto& shape = src->get_shape();
    NPUW_ASSERT(dim < shape.size());
    View view_start = View(shape.size(), 0u);
    View view_end = shape;
    view_start[dim] = offset;
    view_end[dim] = offset + len;
    return ov::npuw::util::view(src, view_start, view_end);
}

template <typename InT>
void to_f32(const ov::Tensor& in, ov::Tensor& out) {
    NPUW_ASSERT(in.is_continuous());
    NPUW_ASSERT(out.is_continuous());
    NPUW_ASSERT(in.get_shape() == out.get_shape());

    if (ov::element::Type_t::f32 == in.get_element_type()) {
        in.copy_to(out);
        return;
    }

    const InT* in_buffer = in.data<InT>();
    NPUW_ASSERT(in_buffer != nullptr);
    const auto out_buffer = out.data<float>();
    NPUW_ASSERT(out_buffer != nullptr);

    // NOTE: ov::parallel_for takes care of splitting the work among threads such way,
    //       that the passed lambda function will be called sequentially
    //       on some part of "in.get_size()" range inside the each thread
    ov::parallel_for(in.get_size(), [in_buffer, out_buffer](int64_t index) {
        out_buffer[index] = static_cast<float>(in_buffer[index]);
    });
}

void ov::npuw::util::to_f32(const ov::Tensor& in, ov::Tensor& out) {
    switch (in.get_element_type()) {
    case ov::element::Type_t::f32:
        ::to_f32<float>(in, out);
        break;
    case ov::element::Type_t::u64:
        ::to_f32<uint64_t>(in, out);
        break;
    case ov::element::Type_t::i64:
        ::to_f32<int64_t>(in, out);
        break;
    case ov::element::Type_t::u32:
        ::to_f32<uint32_t>(in, out);
        break;
    case ov::element::Type_t::i32:
        ::to_f32<int32_t>(in, out);
        break;
    case ov::element::Type_t::u16:
        ::to_f32<uint16_t>(in, out);
        break;
    case ov::element::Type_t::i16:
        ::to_f32<int16_t>(in, out);
        break;
    case ov::element::Type_t::u8:
        ::to_f32<uint8_t>(in, out);
        break;
    case ov::element::Type_t::i8:
        ::to_f32<int8_t>(in, out);
        break;
    case ov::element::Type_t::f16:
        ::to_f32<ov::float16>(in, out);
        break;
    case ov::element::Type_t::bf16:
        ::to_f32<ov::bfloat16>(in, out);
        break;
    default:
        OPENVINO_THROW("Unsupported precision {0}", in.get_element_type().get_type_name());
        break;
    }
}

ov::Tensor ov::npuw::util::to_f16(const ov::Tensor& t) {
    return ov::npuw::util::XARCH::to_f16(t);
}

inline uint8_t tread_4b(const ov::Tensor& t, std::size_t r, std::size_t c, std::size_t COLS) {
    const uint8_t* tdata = static_cast<const uint8_t*>(t.data());
    const uint8_t* trow = tdata + r * COLS / 2;
    const uint8_t* telem = trow + c / 2;
    if (c % 2 == 0) {
        return lo4(*telem);
    }
    return hi4(*telem);
}

template <typename T>
inline T tread(const ov::Tensor& t, std::size_t r, std::size_t c, std::size_t COLS) {
    const T* tdata = static_cast<const T*>(t.data());
    const T* trow = tdata + r * COLS;
    const T* telem = trow + c;
    return *telem;
}

inline void twrite_4b(ov::Tensor& t, uint8_t value, std::size_t r, std::size_t c, std::size_t COLS) {
    uint8_t* tdata = static_cast<uint8_t*>(t.data());
    uint8_t* trow = tdata + r * COLS / 2;
    uint8_t* telem = trow + c / 2;
    if (c % 2 == 0) {
        *telem = (hi4(*telem) << 4) | lo4(value);
    } else {
        *telem = (lo4(value) << 4) | lo4(*telem);
    }
}

template <typename T>
inline void twrite(ov::Tensor& t, T value, std::size_t r, std::size_t c, std::size_t COLS) {
    T* tdata = static_cast<T*>(t.data());
    T* trow = tdata + r * COLS;
    T* telem = trow + c;
    *telem = value;
}

ov::Tensor ov::npuw::util::transpose(const ov::Tensor& t) {
    ov::Shape shape = t.get_shape();
    NPUW_ASSERT(shape.size() == 3);  // Yes, so far only transpose 3D tensors
    NPUW_ASSERT(t.get_element_type() == ov::element::i4 || t.get_element_type() == ov::element::f32);

    ov::Shape tshape = {shape[2], shape[0], shape[1]};
    ov::Tensor tnew(t.get_element_type(), tshape);

    const auto IN_ROWS = shape[0] * shape[1];
    const auto IN_COLS = shape[2];

    switch (t.get_element_type()) {
    case ov::element::i4: {
        NPUW_ASSERT(shape[2] % 2 == 0);
        const uint8_t* src = static_cast<const uint8_t*>(t.data());
        uint8_t* dst = static_cast<uint8_t*>(tnew.data());
        ov::npuw::util::XARCH::transpose_i4(src, dst, IN_ROWS, IN_COLS);
        break;
    }
    case ov::element::f32: {
        const float* src = static_cast<const float*>(t.data());
        float* dst = static_cast<float*>(tnew.data());
        ov::npuw::util::XARCH::transpose_f32(src, dst, IN_ROWS, IN_COLS);
        break;
    }
    default:
        NPUW_ASSERT(false && "Element type is not supported yet");
    }
    return tnew;
}

ov::Tensor ov::npuw::util::permute(const ov::Tensor& t, const std::vector<std::size_t>& axes) {
    ov::Shape shape = t.get_shape();
    NPUW_ASSERT(shape.size() == 3);  // Yes, so far only transpose 3D tensors

    if (axes[0] == 2 && axes[1] == 0 && axes[2] == 1) {
        return transpose(t);
    } else if (axes[0] == 0 && axes[1] == 2 && axes[2] == 1) {
        NPUW_ASSERT(t.get_element_type() == ov::element::i4 || t.get_element_type() == ov::element::f32 ||
                    t.get_element_type() == ov::element::f16);
        ov::Shape tshape = {shape[0], shape[2], shape[1]};
        ov::Tensor tnew(t.get_element_type(), tshape);
        switch (t.get_element_type()) {
        case ov::element::i4: {
            NPUW_ASSERT(shape[2] % 2 == 0);
            const uint8_t* src = static_cast<const uint8_t*>(t.data());
            uint8_t* dst = static_cast<uint8_t*>(tnew.data());
            ov::parallel_for(shape[0], [&](size_t p) {
                const uint8_t* src_ptr = src + p * shape[1] * shape[2] / 2;
                uint8_t* dst_ptr = dst + p * shape[1] * shape[2] / 2;
                ov::npuw::util::XARCH::transpose_i4(src_ptr, dst_ptr, shape[1], shape[2]);
            });
            break;
        }
        case ov::element::f32: {
            const float* src = static_cast<const float*>(t.data());
            float* dst = static_cast<float*>(tnew.data());
            ov::parallel_for(shape[0], [&](size_t p) {
                const float* src_ptr = src + p * shape[1] * shape[2];
                float* dst_ptr = dst + p * shape[1] * shape[2];
                ov::npuw::util::XARCH::transpose_f32(src_ptr, dst_ptr, shape[1], shape[2]);
            });
            break;
        }
        case ov::element::f16: {
            const uint16_t* src = static_cast<const uint16_t*>(t.data());
            uint16_t* dst = static_cast<uint16_t*>(tnew.data());
            ov::parallel_for(shape[0], [&](size_t p) {
                const uint16_t* src_ptr = src + p * shape[1] * shape[2];
                uint16_t* dst_ptr = dst + p * shape[1] * shape[2];
                ov::npuw::util::XARCH::transpose_f16(src_ptr, dst_ptr, shape[1], shape[2]);
            });
            break;
        }
        default:
            NPUW_ASSERT(false && "Element type is not supported yet");
        }
        return tnew;
    } else if (axes[0] == 1 && axes[1] == 0 && axes[2] == 2) {
        NPUW_ASSERT(t.get_element_type() == ov::element::i4 || t.get_element_type() == ov::element::u2 ||
                    t.get_element_type() == ov::element::f16);
        ov::Shape tshape = {shape[1], shape[0], shape[2]};
        ov::Tensor tnew(t.get_element_type(), tshape);
        switch (t.get_element_type()) {
        case ov::element::u2: {
            const uint8_t* src = static_cast<const uint8_t*>(t.data());
            uint8_t* dst = static_cast<uint8_t*>(tnew.data());
            if (shape[2] % 4 == 0) {
                ov::parallel_for2d(shape[0], shape[1], [&](size_t p, size_t r) {
                    std::copy_n(&src[(p * shape[1] + r) * shape[2] / 4],
                                shape[2] / 4,
                                &dst[(r * shape[0] + p) * shape[2] / 4]);
                });
            } else {
                // Rows are not byte-aligned, so move the elements one by one (LSB-first packing)
                std::fill_n(dst, tnew.get_byte_size(), uint8_t{0});
                for (size_t p = 0; p < shape[0]; ++p) {
                    for (size_t r = 0; r < shape[1]; ++r) {
                        for (size_t k = 0; k < shape[2]; ++k) {
                            const size_t src_idx = (p * shape[1] + r) * shape[2] + k;
                            const size_t dst_idx = (r * shape[0] + p) * shape[2] + k;
                            const uint8_t value = (src[src_idx / 4] >> (2 * (src_idx % 4))) & 0x3;
                            dst[dst_idx / 4] |= static_cast<uint8_t>(value << (2 * (dst_idx % 4)));
                        }
                    }
                }
            }
            break;
        }
        case ov::element::i4: {
            NPUW_ASSERT(shape[2] % 2 == 0);
            const uint8_t* src = static_cast<const uint8_t*>(t.data());
            uint8_t* dst = static_cast<uint8_t*>(tnew.data());
            for (size_t p = 0; p < shape[0]; ++p) {
                for (size_t r = 0; r < shape[1]; ++r) {
                    std::copy_n(&src[(p * shape[1] * shape[2] + r * shape[2]) / 2],
                                shape[2] / 2,
                                &dst[(r * shape[0] * shape[2] + p * shape[2]) / 2]);
                }
            }
            break;
        }
        case ov::element::f16: {
            const uint16_t* src = static_cast<const uint16_t*>(t.data());
            uint16_t* dst = static_cast<uint16_t*>(tnew.data());
            ov::parallel_for2d(shape[0], shape[1], [&](size_t p, size_t r) {
                const size_t src_off = (p * shape[1] + r) * shape[2];
                const size_t dst_off = (r * shape[0] + p) * shape[2];
                std::copy_n(src + src_off, shape[2], dst + dst_off);
            });
            break;
        }
        default:
            NPUW_ASSERT(false && "Element type is not supported yet");
        }
        return tnew;
    } else if (axes[0] == 1 && axes[1] == 2 && axes[2] == 0) {
        ov::Shape tshape = {shape[1], shape[2], shape[0]};
        ov::Tensor tnew(t.get_element_type(), tshape);
        switch (t.get_element_type()) {
        case ov::element::f32: {
            const float* src = static_cast<const float*>(t.data());
            float* dst = static_cast<float*>(tnew.data());
            ov::npuw::util::XARCH::transpose_f32(src, dst, shape[0], shape[1] * shape[2]);
            break;
        }
        case ov::element::f16: {
            const uint16_t* src = static_cast<const uint16_t*>(t.data());
            uint16_t* dst = static_cast<uint16_t*>(tnew.data());
            ov::npuw::util::XARCH::transpose_f16(src, dst, shape[0], shape[1] * shape[2]);
            break;
        }
        default:
            NPUW_ASSERT(false && "Element type is not supported yet");
        }
        return tnew;
    } else {
        NPUW_ASSERT(false && "Not supported yet");
    }
}

ov::Tensor ov::npuw::util::concat(const std::vector<ov::Tensor>& tt, std::size_t axis) {
    NPUW_ASSERT(axis == 0 || axis == 2);

    const auto type = tt.front().get_element_type();
    auto shape = tt.front().get_shape();
    std::size_t new_dim = 0;
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> lens;
    for (auto&& t : tt) {
        NPUW_ASSERT(tt.front().get_element_type() == t.get_element_type());
        NPUW_ASSERT(t.is_continuous());

        auto tshape = t.get_shape();
        for (std::size_t d = 0; d < tshape.size(); d++) {
            if (d != axis) {
                NPUW_ASSERT(shape[d] == tshape[d]);
            } else {
                offsets.push_back(new_dim);
                lens.push_back(tshape[d]);
                new_dim += tshape[d];
            }
        }
    }
    shape[axis] = new_dim;

    if (axis == 0) {
        ov::Tensor tnew(tt.front().get_element_type(), shape);
        uint8_t* pDst = static_cast<uint8_t*>(tnew.data());

        const bool is_4bit = (type == ov::element::i4 || type == ov::element::u4);
        ov::parallel_for(tt.size(), [&](size_t t_idx) {
            const uint8_t* pSrc = static_cast<const uint8_t*>(tt[t_idx].data());

            const auto copy_size = lens[t_idx] * shape[1] * shape[2];
            const auto copy_len = is_4bit ? copy_size / 2 : copy_size * type.size();

            const auto dst_offset =
                is_4bit ? offsets[t_idx] * shape[1] * shape[2] / 2 : offsets[t_idx] * shape[1] * shape[2] * type.size();
            uint8_t* pDstIdx = pDst + dst_offset;

            std::copy_n(pSrc, copy_len, pDstIdx);
        });
        return tnew;
    } else if (axis == 2) {
        ov::Tensor tnew(tt.front().get_element_type(), shape);
        uint8_t* pDst = static_cast<uint8_t*>(tnew.data());

        const bool is_4bit = (type == ov::element::i4 || type == ov::element::u4);
        ov::parallel_for(tt.size(), [&](size_t t_idx) {
            const auto& t_src = tt[t_idx];
            for (std::size_t r = 0; r < shape[0] * shape[1]; r++) {
                const auto r_offset = is_4bit ? new_dim * r / 2 : new_dim * r * type.size();
                const auto c_offset = is_4bit ? offsets[t_idx] / 2 : offsets[t_idx] * type.size();
                const auto copy_len = is_4bit ? lens[t_idx] / 2 : lens[t_idx] * type.size();
                uint8_t* pDstRow = pDst + r_offset + c_offset;

                const auto r_offset_src = is_4bit ? lens[t_idx] * r / 2 : lens[t_idx] * r * type.size();
                const uint8_t* pSrc = static_cast<const uint8_t*>(t_src.data());
                const uint8_t* pSrcRow = pSrc + r_offset_src;

                std::copy_n(pSrcRow, copy_len, pDstRow);
            }
        });
        return tnew;
    } else {
        NPUW_ASSERT(false && "Not supported yet");
    }
}

void ov::npuw::util::permute_i4d(const ov::SoPtr<ov::ITensor>& src,
                                 ov::SoPtr<ov::ITensor>& dst,
                                 const std::array<int, 4> order) {
    const auto& src_shape = src->get_shape();
    const auto& dst_shape = dst->get_shape();
    NPUW_ASSERT(src_shape.size() == 4);
    NPUW_ASSERT(dst_shape.size() == 4);

    NPUW_ASSERT(src->get_element_type().bitwidth() >= CHAR_BIT && "Sub-byte permute is not supported");

    const auto& src_s = src->get_strides();
    const auto& dst_s = dst->get_strides();
    const auto elem_size = src->get_element_type().size();

    const auto* src_p = static_cast<uint8_t*>(src->data());
    auto* dst_p = static_cast<uint8_t*>(dst->data());

    for (std::size_t i = 0; i < src_shape[0]; i++) {
        for (std::size_t j = 0; j < src_shape[1]; j++) {
            for (std::size_t k = 0; k < src_shape[2]; k++) {
                for (std::size_t l = 0; l < src_shape[3]; l++) {
                    const std::size_t v_src[4] = {i, j, k, l};  // source vector
                    const auto src_o =
                        v_src[0] * src_s[0] + v_src[1] * src_s[1] + v_src[2] * src_s[2] + v_src[3] * src_s[3];

                    const std::size_t v_dst[4] = {
                        // for order 0,1,3,2:
                        v_src[order[0]],  // i -> i
                        v_src[order[1]],  // j -> j
                        v_src[order[2]],  // k -> l
                        v_src[order[3]],  // l -> k
                    };
                    const auto dst_o =
                        v_dst[0] * dst_s[0] + v_dst[1] * dst_s[1] + v_dst[2] * dst_s[2] + v_dst[3] * dst_s[3];
                    std::copy_n(src_p + src_o, elem_size, dst_p + dst_o);
                }  // l
            }  // k
        }  // j
    }  // i
}

namespace {
template <typename T>
ov::npuw::util::range_1d validMaskRange(const T* data, std::size_t len) {
    using R = ov::npuw::util::range_1d;
    std::size_t range_begin = 0u;
    bool was_set = false;

    for (std::size_t idx = 0u; idx < len; idx++) {
        const bool is_set = static_cast<std::size_t>(data[idx] > 0);

        if (is_set && !was_set) {
            was_set = true;
            range_begin = idx;
        } else if (!is_set && was_set) {
            return R{range_begin, idx};
        }
    }
    return was_set ? R{range_begin, len} : R{0u, 0u};
}
}  // namespace

ov::npuw::util::range_1d ov::npuw::util::validMaskRange(const ov::SoPtr<ov::ITensor>& src) {
    NPUW_ASSERT(src->is_continuous());

    namespace ove = ov::element;
#define HNDL(t, T) \
    case ove::t:   \
        return ::validMaskRange(static_cast<const T*>(src->data()), src->get_size());
    switch (src->get_element_type()) {
        HNDL(i64, int64_t);
        HNDL(i32, int32_t);
    default:
        OPENVINO_THROW("Unsupported type ", src->get_element_type());
    }
#undef HNDL
}

ov::npuw::util::TensorPtr ov::npuw::util::allocMem(const ov::element::Type type,
                                                   const ov::Shape& shape,
                                                   const std::string& device,
                                                   const std::shared_ptr<const ov::IPlugin>& plugin) {
    if (device == "CPU" || ov::shape_size(shape) == 0) {
        return ov::get_tensor_impl(ov::Tensor(type, shape));
    }

    OPENVINO_ASSERT(plugin, "allocMem: plugin must be non-null for non-CPU device '", device, "'");
    auto remote_ctx = plugin->get_core()->get_default_context(device)._ptr;
    OPENVINO_ASSERT(remote_ctx, "allocMem: failed to obtain remote context for device '", device, "'");
    auto remote_tensor = remote_ctx->create_host_tensor(type, shape);
    return ov::get_tensor_impl(ov::make_tensor(remote_tensor));
}

std::string ov::npuw::util::generate_random_string(std::size_t size) {
    static constexpr auto chars = "0123456789"
                                  "abcdefghijklmnopqrstuvwxyz"
                                  "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution dist({}, std::strlen(chars) - 1);
    std::string result(size, '\0');
    std::generate_n(result.begin(), size, [&]() {
        return chars[dist(gen)];
    });
    return result;
}

bool ov::npuw::util::matchStringWithLoRAPattern(const std::string& input, const std::string& pattern_suffix) {
    std::string pattern = "^lora_state.*" + pattern_suffix + "$";
    std::regex regex_pattern(pattern);

    return std::regex_match(input, regex_pattern);
}

bool ov::npuw::util::matchLoRAMatMulAString(const std::string& input) {
    return ov::npuw::util::matchStringWithLoRAPattern(input, LoRANames::MatMul_A);
}

bool ov::npuw::util::matchLoRAMatMulBString(const std::string& input) {
    return ov::npuw::util::matchStringWithLoRAPattern(input, LoRANames::MatMul_B);
}

bool ov::npuw::util::matchLoRAMatMulAlphaString(const std::string& input) {
    return ov::npuw::util::matchStringWithLoRAPattern(input, LoRANames::MatMul_alpha);
}

bool ov::npuw::util::matchLinCacheString(const std::string& input, const std::string& past_or_present) {
    // conv/ssm: the linear-attention states of hybrid models
    static const std::regex past_regex_pattern("^cache_params\\.past\\.(conv|ssm)\\.(\\d+)$");
    static const std::regex present_regex_pattern("^cache_params\\.present\\.(conv|ssm)\\.(\\d+)$");
    const std::regex& regex_pattern = (past_or_present == "past") ? past_regex_pattern : present_regex_pattern;
    return std::regex_match(input, regex_pattern);
}

const std::vector<std::string>& ov::npuw::util::get_qsa_state_kinds() {
    static const std::vector<std::string> kinds = {"block_index_key", "incomplete_index_key", "incomplete_index_rope"};
    return kinds;
}

const std::string& ov::npuw::util::qsa_state_kinds_alternation() {
    static const std::string alternation = [] {
        std::string result;
        for (const auto& kind : get_qsa_state_kinds()) {
            result += (result.empty() ? "" : "|") + kind;
        }
        return result;
    }();
    return alternation;
}

bool ov::npuw::util::matchQSAStateString(const std::string& input, const std::string& past_or_present) {
    // the QSA states renamed by ConvertSparseAttentionToDense (see get_qsa_state_kinds)
    static const std::regex past_regex_pattern("^cache_params\\.past\\.(" + qsa_state_kinds_alternation() +
                                               ")\\.(\\d+)$");
    static const std::regex present_regex_pattern("^cache_params\\.present\\.(" + qsa_state_kinds_alternation() +
                                                  ")\\.(\\d+)$");
    const std::regex& regex_pattern = (past_or_present == "past") ? past_regex_pattern : present_regex_pattern;
    return std::regex_match(input, regex_pattern);
}

bool ov::npuw::util::starts_with_past_lincache(const std::string& input_name) {
    static constexpr const char* past_lin_caches[] = {"cache_params.past.conv", "cache_params.past.ssm"};
    for (const auto* prefix : past_lin_caches) {
        if (ov::npuw::util::starts_with(input_name, prefix)) {
            return true;
        }
    }
    return false;
}

bool ov::npuw::util::starts_with_past_qsa_state(const std::string& input_name) {
    for (const auto& kind : get_qsa_state_kinds()) {
        if (ov::npuw::util::starts_with(input_name, "cache_params.past." + kind)) {
            return true;
        }
    }
    return false;
}

bool ov::npuw::util::is_swa_kv_cache_name(const std::string& input_name) {
    // SWA-managed names carry an extra "swa" segment, e.g. "past_key_values.0.swa.key".
    return input_name.find(".swa.") != std::string::npos;
}

bool ov::npuw::util::is_pa_kv_cache_name(const std::string& input_name) {
    return ov::npuw::util::starts_with(input_name, "key_cache.") ||
           ov::npuw::util::starts_with(input_name, "value_cache.");
}

std::ostream& ov::npuw::util::operator<<(std::ostream& os, const TensorBrief& brief) {
    const auto& tensor = brief.tensor;
    const auto type = tensor->get_element_type();
    const auto n = tensor->get_size();
    os << type << " " << tensor->get_shape();
    const bool readable =
        type == ov::element::f32 || type == ov::element::f16 || type == ov::element::i32 || type == ov::element::i64;
    if (!readable || n == 0 || n > TensorBrief::kMaxStats) {
        return os;
    }
    const auto value_at = [&](std::size_t i) -> double {
        if (type == ov::element::f32) {
            return tensor->data<float>()[i];
        }
        if (type == ov::element::f16) {
            return static_cast<float>(tensor->data<ov::float16>()[i]);
        }
        if (type == ov::element::i32) {
            return tensor->data<int32_t>()[i];
        }
        return static_cast<double>(tensor->data<int64_t>()[i]);
    };
    if (n <= TensorBrief::kMaxInline) {
        os << " {";
        for (std::size_t i = 0; i < n; ++i) {
            os << (i ? ", " : "") << value_at(i);
        }
        return os << "}";
    }
    auto lo = value_at(0), hi = lo, sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto v = value_at(i);
        lo = std::min(lo, v);
        hi = std::max(hi, v);
        sum += v;
    }
    return os << " min=" << lo << " max=" << hi << " mean=" << sum / static_cast<double>(n);
}

void ov::npuw::util::fill_tensor_bytes(ov::SoPtr<ov::ITensor> tensor, uint8_t fill_val) {
    auto* tensor_data = reinterpret_cast<uint8_t*>(tensor->data());
    const size_t byte_size = tensor->get_byte_size();
    std::memset(tensor_data, fill_val, byte_size);
}

bool ov::npuw::util::isPastKeyParam(const std::string& str) {
    // Match any past key param:
    //   - contiguous, e.g. past_key_values.0.key
    //   - block-split, e.g. past_key_values.0.key_block_3, past_key_values.0.key_block_tail
    //   - SWA-managed, e.g. past_key_values.0.swa.key
    static const std::regex pattern(R"(past_key_values\.\d+(?:\.[^.]+)*\.key(_block_(\d+|tail))?)");
    return std::regex_match(str, pattern);
}

bool ov::npuw::util::isPastValueParam(const std::string& str) {
    // Match any past value param:
    //   - contiguous, e.g. past_key_values.0.value
    //   - block-split, e.g. past_key_values.0.value_block_3, past_key_values.0.value_block_tail
    //   - SWA-managed, e.g. past_key_values.0.swa.value
    static const std::regex pattern(R"(past_key_values\.\d+(?:\.[^.]+)*\.value(_block_(\d+|tail))?)");
    return std::regex_match(str, pattern);
}

bool ov::npuw::util::isDQScaleOrZPKey(const std::string& str) {
    // Match DynamicQuantize scale/zp parameters for past key cache
    static const std::regex pattern(R"(DynamicQuantize/\d+/past_key_values/key/(?:scale|zp))");
    return std::regex_match(str, pattern);
}

bool ov::npuw::util::isDQScaleOrZPValue(const std::string& str) {
    // Match DynamicQuantize scale/zp parameters for past value cache
    static const std::regex pattern(R"(DynamicQuantize/\d+/past_key_values/value/(?:scale|zp))");
    return std::regex_match(str, pattern);
}

bool ov::npuw::util::isRestoredPastKeyValueParam(const std::string& str) {
    // Match badly handled KVCache states by StatefulToStateless pass for Whisper.
    static const std::regex restored_pattern(
        R"((input_restored\.past_key_values\.(\d+)\.decoder\.(key|value))(present\.(\d+)\.decoder\.(key|value)))");
    return std::regex_match(str, restored_pattern);
}

std::optional<int> ov::npuw::util::isPastKeyValuesKeyContiguous(const std::string& str) {
    // Match only the single contiguous past key param (no _block_ suffix).
    // Allows optional intermediate parts like "encoder" or "decoder" (for Whisper).
    // Returns the layer index if matched.
    static const std::regex pattern(R"(past_key_values\.(\d+)(?:\.[^.]+)*\.key)");
    std::smatch match;
    if (std::regex_match(str, match, pattern)) {
        int index = std::stoi(match[1].str());
        return index;
    }
    return std::nullopt;
}

std::optional<int> ov::npuw::util::isPastKeyValuesValueContiguous(const std::string& str) {
    // Match only the single contiguous past value param (no _block_ suffix).
    // Allows optional intermediate parts like "encoder" or "decoder" (for Whisper).
    // Returns the layer index if matched.
    static const std::regex pattern(R"(past_key_values\.(\d+)(?:\.[^.]+)*\.value)");
    std::smatch match;
    if (std::regex_match(str, match, pattern)) {
        int index = std::stoi(match[1].str());
        return index;
    }
    return std::nullopt;
}

std::optional<int> ov::npuw::util::isPresentKeyValuesKey(const std::string& str) {
    static const std::regex pattern(R"(present\.(\d+)(?:\.[^.]+)*\.key)");
    std::smatch match;
    if (std::regex_match(str, match, pattern)) {
        int index = std::stoi(match[1].str());
        return index;
    }
    return std::nullopt;
}

std::optional<int> ov::npuw::util::isPresentKeyValuesValue(const std::string& str) {
    static const std::regex pattern(R"(present\.(\d+)(?:\.[^.]+)*\.value)");
    std::smatch match;
    if (std::regex_match(str, match, pattern)) {
        int index = std::stoi(match[1].str());
        return index;
    }
    return std::nullopt;
}

bool ov::npuw::util::isKVCacheName(const std::string& str) {
    return isPastKeyValuesKey(str).has_value() || isPastKeyValuesValue(str).has_value() ||
           isPresentKeyValuesKey(str).has_value() || isPresentKeyValuesValue(str).has_value() ||
           str.find("/" + std::string(constants::past_key_values) + "/") != std::string::npos ||
           str.find("/" + std::string(constants::present) + "/") != std::string::npos;
}

std::string ov::npuw::util::present_to_past_key_values_name(const std::string& output_name) {
    const std::string present_prefix = constants::present;
    const std::string past_prefix = constants::past_key_values;

    if (output_name.rfind(present_prefix, 0) == 0) {
        return past_prefix + output_name.substr(present_prefix.size());
    }

    auto mapped_name = output_name;
    const auto pos = mapped_name.find(present_prefix);
    if (pos != std::string::npos) {
        mapped_name.replace(pos, present_prefix.size(), past_prefix);
    }
    return mapped_name;
}

std::string ov::npuw::util::past_key_values_to_present_name(const std::string& input_name) {
    const std::string present_prefix = constants::present;
    const std::string past_prefix = constants::past_key_values;

    if (input_name.rfind(past_prefix, 0) == 0) {
        return present_prefix + input_name.substr(past_prefix.size());
    }

    auto mapped_name = input_name;
    const auto pos = mapped_name.find(past_prefix);
    if (pos != std::string::npos) {
        mapped_name.replace(pos, past_prefix.size(), present_prefix);
    }
    return mapped_name;
}

std::optional<std::string> ov::npuw::util::resolveKVInputName(
    const std::string& output_name,
    const std::function<bool(const std::string&)>& has_input_name) {
    auto input_name = present_to_past_key_values_name(output_name);
    if (has_input_name(input_name)) {
        return input_name;
    }

    const auto marker = std::string(constants::past_key_values);
    const auto marker_pos = input_name.find(marker);
    if (marker_pos == std::string::npos) {
        return std::nullopt;
    }

    auto canonical_name = input_name.substr(marker_pos);
    if (has_input_name(canonical_name)) {
        return canonical_name;
    }

    return std::nullopt;
}

namespace {

std::vector<ov::npuw::util::SDPAPatternNodes> find_sdpa_pattern_nodes_internal(const std::shared_ptr<ov::Model>& model,
                                                                               bool findAll) {
    // Find decomposed SDPA pattern components
    std::vector<ov::npuw::util::SDPAPatternNodes> pattern_nodes;

    // Collect past key/value parameter nodes once for the whole model.
    // After SplitKVCacheIntoBlocks these may be N block params; otherwise exactly one each.
    std::vector<std::shared_ptr<ov::Node>> all_past_key_params, all_past_value_params;
    for (auto& input : model->inputs()) {
        auto* input_node = input.get_node();
        const auto& input_name = input_node->get_friendly_name();
        if (ov::npuw::util::isPastKeyParam(input_name)) {
            all_past_key_params.push_back(input_node->shared_from_this());
        } else if (ov::npuw::util::isPastValueParam(input_name)) {
            all_past_value_params.push_back(input_node->shared_from_this());
        }
    }

    // Helper lambda to trace from MatMul to find Concat node
    auto find_concat_from_matmul = [](const std::shared_ptr<ov::Node>& matmul_node,
                                      size_t input_idx) -> std::shared_ptr<ov::Node> {
        if (!matmul_node)
            return nullptr;

        auto current_node = matmul_node->input(input_idx).get_source_output().get_node_shared_ptr();

        // Traverse backwards through reshape/transpose operations to find Concat
        while (current_node) {
            if (ov::is_type<ov::op::v0::Concat>(current_node)) {
                return current_node;
            }

            // Allow traversing through Reshape and Transpose
            if (ov::is_type<ov::op::v1::Reshape>(current_node) || ov::is_type<ov::op::v3::Broadcast>(current_node) ||
                ov::is_type<ov::op::v0::Unsqueeze>(current_node) || ov::is_type<ov::op::v1::Transpose>(current_node) ||
                ov::is_type<ov::op::v1::Multiply>(current_node) || ov::is_type<ov::op::v0::Convert>(current_node)) {
                if (current_node->get_input_size() > 0) {
                    current_node = current_node->input(0).get_source_output().get_node_shared_ptr();
                } else {
                    break;
                }
            } else {
                // Stop at other operations
                break;
            }
        }

        return nullptr;
    };

    LOG_DEBUG("Entering find_sdpa_pattern_nodes_internal");
    LOG_BLOCK();
    // Search for the pattern: MatMul -> Add -> Softmax -> MatMul
    auto ops = model->get_ordered_ops();
    for (auto&& node : ops) {
        if (!ov::is_type<ov::op::v8::Softmax>(node))
            continue;
        LOG_DEBUG("Examining node: " << node->get_friendly_name() << " (" << node->get_type_name() << ")");

        ov::npuw::util::SDPAPatternNodes candidate;
        auto& current_node = candidate;
        current_node.softmax_node = node;

        // Check if softmax is fed by Add - TODO: how optional is add?
        auto softmax_input = node->input(0).get_source_output().get_node_shared_ptr();
        if (!ov::is_type<ov::op::v1::Add>(softmax_input)) {
            LOG_DEBUG("Softmax input is not Add(" << softmax_input->get_friendly_name() << "), skipping pattern check");
            continue;
        }
        current_node.add_node = softmax_input;

        // Check if add is fed by MatMul (first MatMul)
        auto add_input0 = current_node.add_node->input(0).get_source_output().get_node_shared_ptr();
        if (!ov::is_type<ov::op::v0::MatMul>(add_input0)) {
            LOG_DEBUG("Add input is not MatMul(" << add_input0->get_friendly_name() << "), skipping pattern check");
            continue;
        }
        current_node.matmul1_node = add_input0;

        // Find Concat node for past key (input 1 of MatMul1)
        current_node.past_key_concat_node = find_concat_from_matmul(current_node.matmul1_node, 1);

        // Check if softmax feeds into MatMul (second MatMul)
        for (auto&& output : node->outputs()) {
            for (auto&& target_input : output.get_target_inputs()) {
                auto target_node = target_input.get_node()->shared_from_this();
                if (ov::is_type<ov::op::v0::MatMul>(target_node)) {
                    current_node.matmul2_node = target_node;

                    // Find Concat node for past value (input 1 of MatMul2)
                    current_node.past_value_concat_node = find_concat_from_matmul(current_node.matmul2_node, 1);
                    break;
                }
            }
            if (current_node.matmul2_node)
                break;
        }
        if (!current_node.matmul2_node) {
            LOG_DEBUG("Softmax does not feed into MatMul, skipping pattern check");
            continue;
        }

        // Attach the model-level KV param nodes collected above.
        candidate.past_key_param_nodes = all_past_key_params;
        candidate.past_value_param_nodes = all_past_value_params;

        // pattern might be not full, say missed concats for example
        current_node.log_pattern(std::to_string(pattern_nodes.size()));

        pattern_nodes.push_back(candidate);
        if (!findAll) {
            break;
        }
    }

    return pattern_nodes;
}
}  // namespace

std::vector<ov::npuw::util::SDPAPatternNodes> ov::npuw::util::find_all_sdpa_pattern_nodes(
    const std::shared_ptr<ov::Model>& model) {
    return find_sdpa_pattern_nodes_internal(model, true);
}

ov::npuw::util::SDPAPatternNodes ov::npuw::util::find_sdpa_pattern_nodes(const std::shared_ptr<ov::Model>& model) {
    auto internal_nodes = find_sdpa_pattern_nodes_internal(model, false);
    if (internal_nodes.size() != 1) {
        return {};
    }
    return internal_nodes.front();
}

std::shared_ptr<ov::op::v0::Parameter> ov::npuw::util::find_mask_parameter(const std::shared_ptr<ov::Node>& add_node) {
    if (!add_node || add_node->get_input_size() < 2) {
        return nullptr;
    }
    // Traverse the Add node's mask input (input 1) upwards to find the Parameter.
    // Only unary ops are allowed along the way.
    auto mask_in_node = add_node->input(1).get_source_output().get_node_shared_ptr();
    while (mask_in_node && !ov::op::util::is_parameter(mask_in_node)) {
        if (mask_in_node->inputs().size() != 1) {
            LOG_WARN("Non-unary or disconnected op on the way from Add to input mask");
            return nullptr;
        }
        mask_in_node = mask_in_node->inputs()[0].get_source_output().get_node_shared_ptr();
    }
    if (mask_in_node && ov::op::util::is_parameter(mask_in_node)) {
        return std::static_pointer_cast<ov::op::v0::Parameter>(mask_in_node);
    }
    return nullptr;
}

bool ov::npuw::util::has_f16_subnormal(const std::shared_ptr<ov::op::v0::Constant>& constant) {
    if (!constant || constant->get_element_type() != ov::element::f16) {
        return false;
    }
    // The smallest positive normal f16 value, 2^-14.
    // NB: std::numeric_limits<ov::float16>::min() is 2^-15, a subnormal.
    const float f16_min_normal = ov::float16::from_bits(0x0400);
    const auto values = constant->cast_vector<float>();
    return std::any_of(values.begin(), values.end(), [f16_min_normal](float value) {
        const float magnitude = std::fabs(value);
        return magnitude != 0.0f && magnitude < f16_min_normal;
    });
}
