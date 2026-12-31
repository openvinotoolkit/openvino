// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "decoder_flatbuffer.h"

#include <cmath>
#include <cstring>
#include <map>

#ifdef FLATBUFFERS_LOCALE_INDEPENDENT
#    undef FLATBUFFERS_LOCALE_INDEPENDENT
#endif
#define FLATBUFFERS_LOCALE_INDEPENDENT 0
#include "flatbuffers/flexbuffers.h"
#include "openvino/core/type/float16.hpp"
#include "schema_generated.h"
#include "utils.hpp"

namespace ov::frontend::tensorflow_lite {

namespace {
void validate_tensor_name(const tflite::Tensor* tensor) {
    FRONT_END_GENERAL_CHECK(tensor != nullptr, "TensorFlow Lite Frontend: tensor pointer is null.");
    FRONT_END_GENERAL_CHECK(tensor->name() != nullptr,
                            "TensorFlow Lite Frontend: tensor has no 'name' field "
                            "(malformed flatbuffer: optional 'name' string is absent).");
}

std::string safe_tensor_name(const tflite::Tensor* tensor) {
    validate_tensor_name(tensor);
    return tensor->name()->str();
}

// Pattern matcher for the comparator region of STABLEHLO_SORT. The LiteRT converter stores the region as a
// separate subgraph with 2N scalar inputs (lhs_0, rhs_0, lhs_1, rhs_1, ...) and one boolean output. The
// region is inspected rather than translated: STABLEHLO_COMPARE has no standalone translator, and the
// subgraphs of the model are not available through NodeContext::get_subgraph for an op that is itself inside
// a subgraph (WHILE body).
//
// Accepted comparators are lexicographic orders over one or more operands:
//   cmp := key | LOGICAL_OR(key, LOGICAL_AND(EQUAL(same args as key), cmp))  (operands of OR/AND in any order)
//   key := LESS | GREATER | STABLEHLO_COMPARE(LT | GT) applied to (lhs_i, rhs_i) or (rhs_i, lhs_i)
// where each argument may be wrapped in the float canonicalization that JAX emits for sort comparators:
//   SELECT(EQUAL(x, 0), 0, x) (-0 -> +0) and SELECT(NOT_EQUAL(x, x), NaN, x) (NaN -> canonical NaN).
// LESS_EQUAL/GREATER_EQUAL and any other structure are rejected (not a strict weak ordering / unknown).
class SortComparatorMatcher {
public:
    SortComparatorMatcher(const tflite::Model* model, const tflite::SubGraph* region)
        : m_model(model),
          m_region(region) {
        const auto inputs = region->inputs();
        for (flatbuffers::uoffset_t i = 0; i < inputs->size(); ++i)
            m_params.emplace(inputs->Get(i), static_cast<int64_t>(i));
        if (const auto ops = region->operators()) {
            for (const auto op : *ops) {
                if (op != nullptr && op->outputs() != nullptr) {
                    for (const auto output : *op->outputs())
                        m_producers[output] = op;
                }
            }
        }
    }

    // Returns the sort keys, most significant first, or an empty vector (see error()) if the comparator is
    // not supported.
    std::vector<ov::AnyMap> match() {
        std::vector<ov::AnyMap> keys;
        if (!match_lexicographic(m_region->outputs()->Get(0), keys)) {
            keys.clear();
            if (m_error.empty())
                m_error = "comparator is not a lexicographic LESS/GREATER comparison of the operands";
        }
        return keys;
    }

    const std::string& error() const {
        return m_error;
    }

private:
    enum class Direction { EQ, NE, GE, GT, LE, LT };
    struct Compare {
        Direction direction;
        bool total_order;
        int32_t lhs, rhs;
    };
    struct Argument {
        int64_t param = -1;  // input position in the region, -1 if not a (canonicalized) region input
        bool zero_canonicalized = false;
        bool nan_canonicalized = false;
        // Stored bytes of the replacement constants (-0 and NaN payloads are not distinguishable as double).
        uint64_t zero_bits = 0;
        uint64_t nan_bits = 0;
    };

    bool fail(const std::string& error) {
        if (m_error.empty())
            m_error = error;
        return false;
    }

    const tflite::Operator* producer(int32_t tensor) const {
        const auto it = m_producers.find(tensor);
        return it != m_producers.end() ? it->second : nullptr;
    }

    std::string type_of(const tflite::Operator* op) const {
        const auto op_codes = m_model->operator_codes();
        if (op_codes == nullptr || op->opcode_index() >= op_codes->size() ||
            op_codes->Get(op->opcode_index()) == nullptr)
            return "<invalid>";
        const auto op_code = op_codes->Get(op->opcode_index());
        const auto deprecated_code = op_code->deprecated_builtin_code();
        const auto code = deprecated_code < tflite::BuiltinOperator_PLACEHOLDER_FOR_GREATER_OP_CODES
                              ? static_cast<tflite::BuiltinOperator>(deprecated_code)
                              : op_code->builtin_code();
        if (code == tflite::BuiltinOperator_CUSTOM)
            return op_code->custom_code() != nullptr ? op_code->custom_code()->str() : "CUSTOM";
        return code >= tflite::BuiltinOperator_MIN && code <= tflite::BuiltinOperator_MAX
                   ? tflite::EnumNameBuiltinOperator(code)
                   : std::to_string(code);
    }

    bool input_pair(const tflite::Operator* op, size_t expected_size) const {
        return op->inputs() != nullptr && op->inputs()->size() == expected_size;
    }

    // Recognizes comparison operators (TFL builtins and STABLEHLO_COMPARE).
    bool get_compare(int32_t tensor, Compare& cmp) {
        const auto op = producer(tensor);
        if (op == nullptr || !input_pair(op, 2))
            return false;
        static const std::map<std::string, Direction> tfl_compares = {{"EQUAL", Direction::EQ},
                                                                      {"NOT_EQUAL", Direction::NE},
                                                                      {"GREATER_EQUAL", Direction::GE},
                                                                      {"GREATER", Direction::GT},
                                                                      {"LESS_EQUAL", Direction::LE},
                                                                      {"LESS", Direction::LT}};
        const auto type = type_of(op);
        cmp.lhs = op->inputs()->Get(0);
        cmp.rhs = op->inputs()->Get(1);
        cmp.total_order = false;
        if (const auto it = tfl_compares.find(type); it != tfl_compares.end()) {
            cmp.direction = it->second;
            return true;
        }
        if (type != "STABLEHLO_COMPARE")
            return false;
        const auto options = op->builtin_options_2_as_StablehloCompareOptions();
        if (options == nullptr)
            return fail("STABLEHLO_COMPARE without StablehloCompareOptions");
        const auto direction = options->comparison_direction();
        if (direction > tflite::StablehloComparisonDirection_MAX)
            return fail("STABLEHLO_COMPARE with unknown comparison_direction " + std::to_string(direction));
        const auto compare_type = options->compare_type();
        if (compare_type > tflite::StablehloComparisonType_MAX)
            return fail("STABLEHLO_COMPARE with unknown compare_type " + std::to_string(compare_type));
        cmp.direction = static_cast<Direction>(direction - tflite::StablehloComparisonDirection_MIN);
        cmp.total_order = compare_type == tflite::StablehloComparisonType_STABLEHLO_COMPARISON_TYPE_FLOAT_TOTAL_ORDER;
        if (compare_type == tflite::StablehloComparisonType_STABLEHLO_COMPARISON_TYPE_SIGNED ||
            compare_type == tflite::StablehloComparisonType_STABLEHLO_COMPARISON_TYPE_UNSIGNED) {
            // A signed comparison of unsigned data (or vice versa) is not the order of the element type.
            const auto tensors = m_region->tensors();
            if (tensors != nullptr && static_cast<flatbuffers::uoffset_t>(cmp.lhs) < tensors->size() &&
                tensors->Get(cmp.lhs) != nullptr) {
                const auto element_type = tensors->Get(cmp.lhs)->type();
                const bool is_unsigned =
                    element_type == tflite::TensorType_UINT8 || element_type == tflite::TensorType_UINT16 ||
                    element_type == tflite::TensorType_UINT32 || element_type == tflite::TensorType_UINT64 ||
                    element_type == tflite::TensorType_BOOL;
                const bool is_signed =
                    element_type == tflite::TensorType_INT8 || element_type == tflite::TensorType_INT16 ||
                    element_type == tflite::TensorType_INT32 || element_type == tflite::TensorType_INT64;
                const bool unsigned_compare =
                    compare_type == tflite::StablehloComparisonType_STABLEHLO_COMPARISON_TYPE_UNSIGNED;
                if ((unsigned_compare && is_signed) || (!unsigned_compare && is_unsigned))
                    return fail(std::string("STABLEHLO_COMPARE with compare_type ") +
                                tflite::EnumNameStablehloComparisonType(compare_type) + " on " +
                                tflite::EnumNameTensorType(element_type) + " operands");
            }
        }
        return true;
    }

    // Reads a constant floating-point scalar as double and, if `bits` is set, its stored bytes.
    bool get_scalar(int32_t tensor_index, double& value, uint64_t* bits = nullptr) const {
        const auto tensors = m_region->tensors();
        const auto buffers = m_model->buffers();
        if (tensors == nullptr || buffers == nullptr || tensor_index < 0 ||
            static_cast<flatbuffers::uoffset_t>(tensor_index) >= tensors->size())
            return false;
        const auto tensor = tensors->Get(tensor_index);
        if (tensor == nullptr || tensor->buffer() >= buffers->size() || buffers->Get(tensor->buffer()) == nullptr)
            return false;
        const auto data = buffers->Get(tensor->buffer())->data();
        if (data == nullptr)
            return false;
        const auto bytes = data->data();
        const auto size = data->size();
        if (bits != nullptr && size <= sizeof(*bits)) {
            *bits = 0;
            std::memcpy(bits, bytes, size);
        }
        switch (tensor->type()) {
        case tflite::TensorType_FLOAT32: {
            float v;
            if (size != sizeof(v))
                return false;
            std::memcpy(&v, bytes, sizeof(v));
            value = v;
            return true;
        }
        case tflite::TensorType_FLOAT64:
            if (size != sizeof(double))
                return false;
            std::memcpy(&value, bytes, sizeof(value));
            return true;
        case tflite::TensorType_FLOAT16: {
            uint16_t bits;
            if (size != sizeof(bits))
                return false;
            std::memcpy(&bits, bytes, sizeof(bits));
            value = static_cast<double>(static_cast<float>(ov::float16::from_bits(bits)));
            return true;
        }
        default:
            return false;
        }
    }

    // Position of the tensor among the region inputs, or -1.
    int64_t param_of(int32_t tensor) const {
        const auto it = m_params.find(tensor);
        return it != m_params.end() ? it->second : -1;
    }

    // Matches SELECT(cond, constant, on_false) where cond is a (not TOTALORDER) comparison.
    bool get_canonicalization(int32_t tensor,
                              Compare& cmp,
                              double& value,
                              int32_t& on_false,
                              uint64_t* bits = nullptr) {
        const auto op = producer(tensor);
        if (op == nullptr || !input_pair(op, 3))
            return false;
        const auto type = type_of(op);
        if (type != "SELECT" && type != "SELECT_V2" && type != "STABLEHLO_SELECT")
            return false;
        if (!get_compare(op->inputs()->Get(0), cmp) || !get_scalar(op->inputs()->Get(1), value, bits))
            return false;
        // A TOTALORDER comparison does not test for zero (-0 != +0) or NaN (NaN == NaN).
        if (cmp.total_order)
            return false;
        on_false = op->inputs()->Get(2);
        return true;
    }

    // -0 -> +0: SELECT(EQUAL(x, 0), 0, x), with the EQUAL arguments in either order.
    bool is_zero_canonicalization(const Compare& cmp, double value, int32_t on_false) const {
        double zero = 1.0;
        return cmp.direction == Direction::EQ && value == 0.0 &&
               ((cmp.lhs == on_false && get_scalar(cmp.rhs, zero) && zero == 0.0) ||
                (cmp.rhs == on_false && get_scalar(cmp.lhs, zero) && zero == 0.0));
    }

    // The region input of `tensor` if it is a region input or its zero canonicalization, otherwise -1.
    int64_t zero_canonicalized_param(int32_t tensor) {
        if (const auto param = param_of(tensor); param >= 0)
            return param;
        Compare cmp;
        double value = 0.0;
        int32_t on_false = -1;
        if (get_canonicalization(tensor, cmp, value, on_false) && is_zero_canonicalization(cmp, value, on_false))
            return param_of(on_false);
        return -1;
    }

    // Peels the JAX float canonicalization (SELECT(EQUAL(x, 0), 0, x) and SELECT(NOT_EQUAL(x, x), NaN, x),
    // each at most once and in either order) and returns the region input the tensor is derived from. The
    // matching is iterative with a fixed number of steps, so the time does not depend on the region structure.
    Argument strip(int32_t tensor) {
        Argument arg;
        int64_t nan_tested = -1;
        // at most two canonicalizations followed by a region input
        for (int step = 0; step < 3; ++step) {
            if (const auto param = param_of(tensor); param >= 0) {
                if (arg.nan_canonicalized && param != nan_tested)
                    return {};
                arg.param = param;
                return arg;
            }
            Compare cmp;
            double value = 0.0;
            int32_t on_false = -1;
            uint64_t bits = 0;
            if (!get_canonicalization(tensor, cmp, value, on_false, &bits))
                return {};
            if (!arg.zero_canonicalized && is_zero_canonicalization(cmp, value, on_false)) {
                arg.zero_canonicalized = true;
                arg.zero_bits = bits;
            } else if (!arg.nan_canonicalized && cmp.direction == Direction::NE && std::isnan(value)) {
                // NaN -> canonical NaN: SELECT(NOT_EQUAL(y, y), NaN, x), where y is the region input that x is
                // derived from, or its zero canonicalization
                if (std::signbit(value)) {
                    fail("NaN canonicalization to a negative NaN is not supported");
                    return {};
                }
                if (cmp.lhs != cmp.rhs)
                    return {};
                nan_tested = zero_canonicalized_param(cmp.lhs);
                if (nan_tested < 0)
                    return {};
                arg.nan_canonicalized = true;
                arg.nan_bits = bits;
            } else {
                return {};
            }
            tensor = on_false;
        }
        return {};
    }

    // key := LESS/GREATER/STABLEHLO_COMPARE(LT/GT) of (lhs_i, rhs_i) in either order.
    bool match_key(int32_t tensor, ov::AnyMap& key, Compare& cmp) {
        if (!get_compare(tensor, cmp))
            return false;
        if (cmp.direction == Direction::LE || cmp.direction == Direction::GE)
            return fail("LESS_EQUAL/GREATER_EQUAL comparators are not a strict weak ordering");
        if (cmp.direction != Direction::LT && cmp.direction != Direction::GT)
            return false;
        const auto lhs = strip(cmp.lhs);
        const auto rhs = strip(cmp.rhs);
        if (lhs.param < 0 || rhs.param < 0)
            return false;
        if (lhs.param / 2 != rhs.param / 2 || lhs.param == rhs.param)
            return fail("comparison of region inputs " + std::to_string(lhs.param) + " and " +
                        std::to_string(rhs.param) + " is not a comparison of lhs and rhs of one operand");
        // Different replacements (e.g. +0 for lhs and -0 for rhs) change TOTALORDER comparisons and tie tests.
        if (lhs.zero_canonicalized != rhs.zero_canonicalized || lhs.nan_canonicalized != rhs.nan_canonicalized ||
            lhs.zero_bits != rhs.zero_bits || lhs.nan_bits != rhs.nan_bits)
            return fail("lhs and rhs of a key comparison are canonicalized differently");
        // LT(lhs, rhs) and GT(rhs, lhs) sort ascending; GT(lhs, rhs) and LT(rhs, lhs) sort descending.
        const bool lhs_first = lhs.param % 2 == 0;
        key = {{"operand", static_cast<int64_t>(lhs.param / 2)},
               {"descending", (cmp.direction == Direction::GT) == lhs_first},
               {"total_order", cmp.total_order},
               {"zero_canonicalized", lhs.zero_canonicalized},
               {"nan_canonicalized", lhs.nan_canonicalized}};
        return true;
    }

    bool match_lexicographic(int32_t tensor, std::vector<ov::AnyMap>& keys) {
        ov::AnyMap key;
        Compare key_cmp;
        if (keys.size() >= 64)
            return fail("too many sort keys");
        const auto op = producer(tensor);
        if (op == nullptr)
            return false;
        const auto type = type_of(op);
        if (type != "LOGICAL_OR" && type != "STABLEHLO_OR") {
            if (!match_key(tensor, key, key_cmp))
                return false;
            keys.push_back(key);
            return true;
        }
        if (!input_pair(op, 2))
            return false;
        for (int order = 0; order < 2; ++order) {
            const int32_t first = op->inputs()->Get(order);
            const int32_t second = op->inputs()->Get(1 - order);
            const auto and_op = producer(second);
            if (and_op == nullptr || !input_pair(and_op, 2) ||
                (type_of(and_op) != "LOGICAL_AND" && type_of(and_op) != "STABLEHLO_AND"))
                continue;
            if (!match_key(first, key, key_cmp))
                continue;
            for (int and_order = 0; and_order < 2; ++and_order) {
                Compare eq;
                if (!get_compare(and_op->inputs()->Get(and_order), eq) || eq.direction != Direction::EQ)
                    continue;
                // The equality must compare the same (canonicalized) tensors as the key comparison.
                if (!((eq.lhs == key_cmp.lhs && eq.rhs == key_cmp.rhs) ||
                      (eq.lhs == key_cmp.rhs && eq.rhs == key_cmp.lhs)))
                    continue;
                // A FLOAT tie test with a TOTALORDER key (or vice versa) groups NaN or -0/+0 differently from the key.
                if (eq.total_order != key_cmp.total_order) {
                    fail("the equality comparison of a lexicographic comparator must use the compare type of its key "
                         "comparison (FLOAT_TOTAL_ORDER or not)");
                    continue;
                }
                keys.push_back(key);
                if (match_lexicographic(and_op->inputs()->Get(1 - and_order), keys))
                    return true;
                keys.pop_back();
            }
        }
        return false;
    }

    const tflite::Model* m_model;
    const tflite::SubGraph* m_region;
    std::map<int32_t, int64_t> m_params;
    std::map<int32_t, const tflite::Operator*> m_producers;
    std::string m_error;
};

// Returns the keys of the STABLEHLO_SORT comparator (std::vector<ov::AnyMap>, most significant first, each with
// "operand", "descending", "total_order", "zero_canonicalized" and "nan_canonicalized") or a std::string describing
// why the comparator is not supported.
ov::Any analyze_sort_comparator(const tflite::Model* model, int32_t subgraph_index, size_t num_operands) {
    FRONT_END_GENERAL_CHECK(model != nullptr && model->subgraphs() != nullptr,
                            "STABLEHLO_SORT: the model subgraphs are not accessible");
    const auto subgraphs = model->subgraphs();
    FRONT_END_GENERAL_CHECK(
        subgraph_index > 0 && static_cast<flatbuffers::uoffset_t>(subgraph_index) < subgraphs->size(),
        "STABLEHLO_SORT: comparator_subgraph_index ",
        subgraph_index,
        " is out of range. Number of subgraphs: ",
        subgraphs->size());
    const auto region = subgraphs->Get(subgraph_index);
    FRONT_END_GENERAL_CHECK(region != nullptr && region->inputs() != nullptr && region->outputs() != nullptr,
                            "STABLEHLO_SORT: malformed comparator subgraph ",
                            subgraph_index);
    if (region->inputs()->size() != 2 * num_operands || region->outputs()->size() != 1) {
        return std::string("comparator with ") + std::to_string(region->inputs()->size()) + " inputs and " +
               std::to_string(region->outputs()->size()) + " outputs for " + std::to_string(num_operands) +
               " operands (expected " + std::to_string(2 * num_operands) + " inputs and 1 output)";
    }
    SortComparatorMatcher matcher(model, region);
    auto keys = matcher.match();
    if (keys.empty())
        return matcher.error();
    // Raw totalOrder orders NaNs by sign and payload, which OpenVINO cannot observe (there is no bitcast), so a
    // FLOAT_TOTAL_ORDER key on floating-point data must canonicalize NaNs first (as the comparators emitted by JAX do).
    const auto tensors = region->tensors();
    for (const auto& key : keys) {
        if (!key.at("total_order").as<bool>() || key.at("nan_canonicalized").as<bool>())
            continue;
        const auto operand = key.at("operand").as<int64_t>();
        const auto param = region->inputs()->Get(static_cast<flatbuffers::uoffset_t>(2 * operand));
        if (tensors == nullptr || param < 0 || static_cast<flatbuffers::uoffset_t>(param) >= tensors->size() ||
            tensors->Get(param) == nullptr)
            continue;
        const auto type = tensors->Get(param)->type();
        if (type == tflite::TensorType_FLOAT16 || type == tflite::TensorType_FLOAT32 ||
            type == tflite::TensorType_FLOAT64 || type == tflite::TensorType_BFLOAT16) {
            return std::string("FLOAT_TOTAL_ORDER key on floating-point operand ") + std::to_string(operand) +
                   " without NaN canonicalization (raw totalOrder distinguishes the sign and payload of NaNs)";
        }
    }
    return keys;
}

TensorMetaInfo extract_tensor_meta_info(const TensorInfo& tensor_info) {
    TensorMetaInfo tensor_meta_info;
    const auto tensor = tensor_info.tensor;
    const uint8_t* tensor_data =
        (tensor_info.buffer && tensor_info.buffer->data() ? tensor_info.buffer->data()->data() : nullptr);
    const size_t tensor_data_size =
        (tensor_info.buffer && tensor_info.buffer->data() ? tensor_info.buffer->data()->size() : 0);

    tensor_meta_info.m_partial_shape =
        ov::frontend::tensorflow_lite::get_ov_shape(tensor->shape(), tensor->shape_signature());
    tensor_meta_info.m_element_type = ov::frontend::tensorflow_lite::get_ov_type(tensor->type());
    tensor_meta_info.m_quantization_info = ov::frontend::tensorflow_lite::get_quantization(tensor->quantization());
    tensor_meta_info.m_sparsity_info = ov::frontend::tensorflow_lite::get_sparsity(tensor->shape(),
                                                                                   tensor->sparsity(),
                                                                                   tensor_meta_info.m_element_type,
                                                                                   tensor_data,
                                                                                   tensor_data_size);
    tensor_meta_info.m_tensor_data = tensor_data;
    tensor_meta_info.m_tensor_data_size = tensor_data_size;
    tensor_meta_info.m_tensor_name = safe_tensor_name(tensor);

    return tensor_meta_info;
}
}  // namespace

size_t DecoderFlatBuffer::get_input_size() const {
    return m_input_info.size();
}

void DecoderFlatBuffer::get_input_node(size_t input_port_idx,
                                       std::string& producer_name,
                                       std::string& producer_output_port_name,
                                       size_t& producer_output_port_index) const {
    const auto inputs = m_node_def->inputs();
    FRONT_END_GENERAL_CHECK(inputs->size() > input_port_idx,
                            "Input port index is out of range for node ",
                            get_op_name(),
                            ". Requested input index: ",
                            input_port_idx,
                            ". Number of inputs: ",
                            inputs->size());
    auto input_tensor_idx = (*inputs)[static_cast<flatbuffers::uoffset_t>(input_port_idx)];
    auto tensor = m_input_info.at(input_port_idx).tensor;
    producer_name = safe_tensor_name(tensor);
    producer_output_port_index = input_tensor_idx;
}

const std::string& DecoderFlatBuffer::get_op_type() const {
    return m_type;
}

const std::string& DecoderFlatBuffer::get_op_name() const {
    return m_name;
}

size_t DecoderFlatBuffer::get_output_size() const {
    return m_node_def->outputs()->size();
}

std::string DecoderFlatBuffer::get_input_tensor_name(size_t idx) const {
    FRONT_END_GENERAL_CHECK(idx < get_input_size(), "Requested input is out-of-range");
    return safe_tensor_name(m_input_info.at(idx).tensor);
}

ov::element::Type DecoderFlatBuffer::get_input_tensor_type(size_t idx) const {
    FRONT_END_GENERAL_CHECK(idx < get_input_size(), "Requested input is out-of-range");
    return get_ov_type(m_input_info.at(idx).tensor->type());
}

std::string DecoderFlatBuffer::get_output_tensor_name(size_t idx) const {
    FRONT_END_GENERAL_CHECK(idx < get_output_size(), "Requested output is out-of-range");
    return safe_tensor_name(m_output_info.at(idx).tensor);
}

ov::element::Type DecoderFlatBuffer::get_output_tensor_type(size_t idx) const {
    FRONT_END_GENERAL_CHECK(idx < get_output_size(), "Requested output is out-of-range");
    return get_ov_type(m_output_info.at(idx).tensor->type());
}

std::shared_ptr<ov::frontend::tensorflow_lite::TensorLitePlace> DecoderFlatBuffer::decode_input_tensor(
    size_t idx,
    const ov::frontend::InputModel& model) const {
    FRONT_END_GENERAL_CHECK(idx < get_input_size(), "Requested input is out-of-range");
    return decode_tensor(m_input_info.at(idx), model);
}

std::shared_ptr<ov::frontend::tensorflow_lite::TensorLitePlace> DecoderFlatBuffer::decode_output_tensor(
    size_t idx,
    const ov::frontend::InputModel& model) const {
    FRONT_END_GENERAL_CHECK(idx < get_output_size(), "Requested output is out-of-range");
    return decode_tensor(m_output_info.at(idx), model);
}

std::shared_ptr<ov::frontend::tensorflow_lite::TensorLitePlace> DecoderFlatBuffer::decode_tensor(
    const ov::frontend::tensorflow_lite::TensorInfo& tensor_info,
    const ov::frontend::InputModel& model) const {
    const auto tensor = tensor_info.tensor;
    std::vector<std::string> names = {safe_tensor_name(tensor)};
    const uint8_t* tensor_data =
        (tensor_info.buffer && tensor_info.buffer->data() ? tensor_info.buffer->data()->data() : nullptr);
    const size_t tensor_data_size =
        (tensor_info.buffer && tensor_info.buffer->data() ? tensor_info.buffer->data()->size() : 0);

    return std::make_shared<ov::frontend::tensorflow_lite::TensorLitePlace>(
        model,
        ov::frontend::tensorflow_lite::get_ov_shape(tensor->shape(), tensor->shape_signature()),
        ov::frontend::tensorflow_lite::get_ov_type(tensor->type()),
        names,
        ov::frontend::tensorflow_lite::get_quantization(tensor->quantization()),
        ov::frontend::tensorflow_lite::get_sparsity(tensor->shape(),
                                                    tensor->sparsity(),
                                                    ov::frontend::tensorflow_lite::get_ov_type(tensor->type()),
                                                    tensor_data,
                                                    tensor_data_size),
        tensor_data,
        tensor_data_size);
}

ov::Any get_value_as_ov_any(const flexbuffers::Reference& value) {
#define CASE_MACRO(fbt, as_stmt) \
    case flexbuffers::fbt:       \
        return {value.as_stmt()};
    switch (value.GetType()) {
        CASE_MACRO(FBT_INT, AsInt32)
        CASE_MACRO(FBT_INDIRECT_INT, AsInt32)
        CASE_MACRO(FBT_UINT, AsUInt32)
        CASE_MACRO(FBT_INDIRECT_UINT, AsUInt32)
        CASE_MACRO(FBT_FLOAT, AsFloat)
        CASE_MACRO(FBT_INDIRECT_FLOAT, AsFloat)
        CASE_MACRO(FBT_STRING, AsString)
        CASE_MACRO(FBT_BOOL, AsBool)
    default:
        return {};
    }
}

ov::Any DecoderFlatBuffer::get_attribute(const std::string& name) const {
    if (name == "new_shape" && m_type == "RESHAPE") {
        bool has_attribute = this->has_attribute(&tflite::ReshapeOptions::new_shape);
        if (has_attribute) {
            auto reshape_new_shape = this->get_attribute(&tflite::ReshapeOptions::new_shape);
            const auto new_shape = std::vector<int64_t>(reshape_new_shape->begin(), reshape_new_shape->end());
            return new_shape;
        } else {
            return {};
        }
    } else if (name == "output_type" && m_type == "ARG_MIN") {
        bool has_attribute = this->has_attribute(&tflite::ArgMinOptions::output_type);
        if (has_attribute) {
            return get_ov_type(this->get_attribute(&tflite::ArgMinOptions::output_type));
        } else {
            return {};
        }
    } else if (name == "output_type" && m_type == "ARG_MAX") {
        bool has_attribute = this->has_attribute(&tflite::ArgMaxOptions::output_type);
        if (has_attribute) {
            return get_ov_type(this->get_attribute(&tflite::ArgMaxOptions::output_type));
        } else {
            return {};
        }
    } else if (name == "adj_x" && m_type == "BATCH_MATMUL") {
        bool has_attribute = this->has_attribute(&tflite::BatchMatMulOptions::adj_x);
        if (has_attribute) {
            return this->get_attribute(&tflite::BatchMatMulOptions::adj_x);
        } else {
            return {};
        }
    } else if (name == "adj_y" && m_type == "BATCH_MATMUL") {
        bool has_attribute = this->has_attribute(&tflite::BatchMatMulOptions::adj_y);
        if (has_attribute) {
            return this->get_attribute(&tflite::BatchMatMulOptions::adj_y);
        } else {
            return {};
        }
    } else if (name == "DstT" && m_type == "CAST") {
        return this->get_output_tensor_type(0);
    } else if (name == "axis" && m_type == "CONCATENATION") {
        return static_cast<int64_t>(this->get_attribute(&tflite::ConcatenationOptions::axis));
    } else if (name == "block_size" && m_type == "DEPTH_TO_SPACE") {
        return static_cast<int64_t>(this->get_attribute(&tflite::DepthToSpaceOptions::block_size));
    } else if (name == "axis" && m_type == "GATHER") {
        return this->get_attribute(&tflite::GatherOptions::axis);
    } else if (name == "batch_dims" && m_type == "GATHER") {
        return this->get_attribute(&tflite::GatherOptions::batch_dims);
    } else if (name == "alpha" && m_type == "LEAKY_RELU") {
        return this->get_attribute(&tflite::LeakyReluOptions::alpha);
    } else if (name == "mode" && m_type == "MIRROR_PAD") {
        return std::string(EnumNameMirrorPadMode(this->get_attribute(&tflite::MirrorPadOptions::mode)));
    } else if (name == "axis" && m_type == "ONE_HOT") {
        return static_cast<int64_t>(this->get_attribute(&tflite::OneHotOptions::axis));
    } else if (name == "axis" && m_type == "PACK") {
        return static_cast<int64_t>(this->get_attribute(&tflite::PackOptions::axis));
    } else if (name == "align_corners" && m_type == "RESIZE_BILINEAR") {
        return this->get_attribute(&tflite::ResizeBilinearOptions::align_corners);
    } else if (name == "half_pixel_centers" && m_type == "RESIZE_BILINEAR") {
        return this->get_attribute(&tflite::ResizeBilinearOptions::half_pixel_centers);
    } else if (name == "align_corners" && m_type == "RESIZE_NEAREST_NEIGHBOR") {
        return this->get_attribute(&tflite::ResizeNearestNeighborOptions::align_corners);
    } else if (name == "half_pixel_centers" && m_type == "RESIZE_NEAREST_NEIGHBOR") {
        return false;
    } else if (name == "seq_dim" && m_type == "REVERSE_SEQUENCE") {
        return static_cast<int64_t>(this->get_attribute(&tflite::ReverseSequenceOptions::seq_dim));
    } else if (name == "batch_dim" && m_type == "REVERSE_SEQUENCE") {
        return static_cast<int64_t>(this->get_attribute(&tflite::ReverseSequenceOptions::batch_dim));
    } else if (name == "out_type" && m_type == "SHAPE") {
        return get_ov_type(this->get_attribute(&tflite::ShapeOptions::out_type));
    } else if (name == "beta" && m_type == "SOFTMAX") {
        return this->get_attribute(&tflite::SoftmaxOptions::beta);
    } else if (name == "block_size" && m_type == "SPACE_TO_DEPTH") {
        return static_cast<int64_t>(this->get_attribute(&tflite::SpaceToDepthOptions::block_size));
    } else if (name == "num_split" && m_type == "SPLIT") {
        return static_cast<int64_t>(this->get_attribute(&tflite::SplitOptions::num_splits));
    } else if (name == "axis" && m_type == "SQUEEZE") {
        auto squeeze_dims = this->get_attribute(&tflite::SqueezeOptions::squeeze_dims);
        std::vector<int64_t> axes{squeeze_dims->begin(), squeeze_dims->end()};
        return axes;
    } else if (m_type == "STABLEHLO_SORT") {
        const auto opts = m_node_def->builtin_options_2_as<tflite::StablehloSortOptions>();
        FRONT_END_GENERAL_CHECK(opts != nullptr, "StablehloSortOptions not found for STABLEHLO_SORT op");
        if (name == "dimension")
            return static_cast<int64_t>(opts->dimension());
        if (name == "is_stable")
            return opts->is_stable();
        if (name == "comparator") {
            if (!flatbuffers::IsFieldPresent(opts, tflite::StablehloSortOptions::VT_COMPARATOR_SUBGRAPH_INDEX))
                return {};
            return analyze_sort_comparator(m_model, opts->comparator_subgraph_index(), get_input_size());
        }
        return {};
    } else if (name == "begin_mask" && m_type == "STRIDED_SLICE") {
        return static_cast<int64_t>(this->get_attribute(&tflite::StridedSliceOptions::begin_mask));
    } else if (name == "end_mask" && m_type == "STRIDED_SLICE") {
        return static_cast<int64_t>(this->get_attribute(&tflite::StridedSliceOptions::end_mask));
    } else if (name == "new_axis_mask" && m_type == "STRIDED_SLICE") {
        return static_cast<int64_t>(this->get_attribute(&tflite::StridedSliceOptions::new_axis_mask));
    } else if (name == "ellipsis_mask" && m_type == "STRIDED_SLICE") {
        return static_cast<int64_t>(this->get_attribute(&tflite::StridedSliceOptions::ellipsis_mask));
    } else if (name == "shrink_axis_mask" && m_type == "STRIDED_SLICE") {
        return static_cast<int64_t>(this->get_attribute(&tflite::StridedSliceOptions::shrink_axis_mask));
    } else if (name == "axis" && m_type == "UNPACK") {
        return static_cast<int64_t>(this->get_attribute(&tflite::UnpackOptions::axis));
    } else if (name == "num" && m_type == "UNPACK") {
        return static_cast<int64_t>(this->get_attribute(&tflite::UnpackOptions::num));
    } else if (name == "out_idx" && m_type == "UNIQUE") {
        return get_ov_type(this->get_attribute(&tflite::UniqueOptions::idx_out_type));
    } else if (name == "cond_subgraph_index" && m_type == "WHILE") {
        return this->get_attribute(&tflite::WhileOptions::cond_subgraph_index);
    } else if (name == "body_subgraph_index" && m_type == "WHILE") {
        return this->get_attribute(&tflite::WhileOptions::body_subgraph_index);
    } else if (name == "composite_name" && m_type == "STABLEHLO_COMPOSITE") {
        const auto opts = m_node_def->builtin_options_2_as<tflite::StableHLOCompositeOptions>();
        FRONT_END_GENERAL_CHECK(opts != nullptr, "StableHLOCompositeOptions not found for STABLEHLO_COMPOSITE op");
        FRONT_END_GENERAL_CHECK(opts->name() != nullptr, "composite_name is missing in STABLEHLO_COMPOSITE op");
        return std::string(opts->name()->str());
    } else if (name == "decomposition_subgraph_index" && m_type == "STABLEHLO_COMPOSITE") {
        const auto opts = m_node_def->builtin_options_2_as<tflite::StableHLOCompositeOptions>();
        FRONT_END_GENERAL_CHECK(opts != nullptr, "StableHLOCompositeOptions not found for STABLEHLO_COMPOSITE op");
        // The flatbuffer accessor returns the schema default (0) when the field is absent, so probe
        // the vtable to distinguish "missing" from a genuine value.
        if (!flatbuffers::IsFieldPresent(opts, tflite::StableHLOCompositeOptions::VT_DECOMPOSITION_SUBGRAPH_INDEX)) {
            return {};
        }
        return static_cast<int32_t>(opts->decomposition_subgraph_index());
    } else if (name == "strides" && m_type == "CONV_2D") {
        return std::vector<int64_t>{1,
                                    this->get_attribute(&tflite::Conv2DOptions::stride_h),
                                    this->get_attribute(&tflite::Conv2DOptions::stride_w),
                                    1};
    } else if (name == "padding" && m_type == "CONV_2D") {
        return std::string(EnumNamePadding(this->get_attribute(&tflite::Conv2DOptions::padding)));
    } else if (name == "dilations" && m_type == "CONV_2D") {
        return std::vector<int64_t>{1,
                                    this->get_attribute(&tflite::Conv2DOptions::dilation_h_factor),
                                    this->get_attribute(&tflite::Conv2DOptions::dilation_w_factor),
                                    1};
    } else if (name == "data_format" && m_type == "CONV_2D") {
        return "NHWC";
    } else if (name == "activation" && m_type == "CONV_2D") {
        return EnumNameActivationFunctionType(this->get_attribute(&tflite::Conv2DOptions::fused_activation_function));
    } else if (name == "strides" && m_type == "CONV_3D") {
        return std::vector<int64_t>{1,
                                    this->get_attribute(&tflite::Conv3DOptions::stride_d),
                                    this->get_attribute(&tflite::Conv3DOptions::stride_h),
                                    this->get_attribute(&tflite::Conv3DOptions::stride_w),
                                    1};
    } else if (name == "padding" && m_type == "CONV_3D") {
        return std::string(EnumNamePadding(this->get_attribute(&tflite::Conv3DOptions::padding)));
    } else if (name == "dilations" && m_type == "CONV_3D") {
        return std::vector<int64_t>{1,
                                    this->get_attribute(&tflite::Conv3DOptions::dilation_d_factor),
                                    this->get_attribute(&tflite::Conv3DOptions::dilation_h_factor),
                                    this->get_attribute(&tflite::Conv3DOptions::dilation_w_factor),
                                    1};
    } else if (name == "data_format" && m_type == "CONV_3D") {
        return "NDHWC";
    } else if (name == "activation" && m_type == "CONV_3D") {
        return EnumNameActivationFunctionType(this->get_attribute(&tflite::Conv3DOptions::fused_activation_function));
    } else if (name == "strides" && m_type == "DEPTHWISE_CONV_2D") {
        return std::vector<int64_t>{1,
                                    this->get_attribute(&tflite::DepthwiseConv2DOptions::stride_h),
                                    this->get_attribute(&tflite::DepthwiseConv2DOptions::stride_w),
                                    1};
    } else if (name == "padding" && m_type == "DEPTHWISE_CONV_2D") {
        return std::string(EnumNamePadding(this->get_attribute(&tflite::DepthwiseConv2DOptions::padding)));
    } else if (name == "dilations" && m_type == "DEPTHWISE_CONV_2D") {
        return std::vector<int64_t>{1,
                                    this->get_attribute(&tflite::DepthwiseConv2DOptions::dilation_h_factor),
                                    this->get_attribute(&tflite::DepthwiseConv2DOptions::dilation_w_factor),
                                    1};
    } else if (name == "data_format" && m_type == "DEPTHWISE_CONV_2D") {
        return "NHWC";
    } else if (name == "activation" && m_type == "DEPTHWISE_CONV_2D") {
        return EnumNameActivationFunctionType(
            this->get_attribute(&tflite::DepthwiseConv2DOptions::fused_activation_function));
    } else if (name == "group" && m_type == "DEPTHWISE_CONV_2D") {
        return this->get_attribute(&tflite::DepthwiseConv2DOptions::depth_multiplier);
    } else if (name == "strides" && (m_type == "MAX_POOL_2D" || m_type == "AVERAGE_POOL_2D")) {
        return std::vector<int64_t>{1,
                                    this->get_attribute(&tflite::Pool2DOptions::stride_h),
                                    this->get_attribute(&tflite::Pool2DOptions::stride_w),
                                    1};
    } else if (name == "padding" && (m_type == "MAX_POOL_2D" || m_type == "AVERAGE_POOL_2D")) {
        return std::string(EnumNamePadding(this->get_attribute(&tflite::Pool2DOptions::padding)));
    } else if (name == "ksize" && (m_type == "MAX_POOL_2D" || m_type == "AVERAGE_POOL_2D")) {
        return std::vector<int64_t>{1,
                                    this->get_attribute(&tflite::Pool2DOptions::filter_height),
                                    this->get_attribute(&tflite::Pool2DOptions::filter_width),
                                    1};
    } else if (name == "data_format" && (m_type == "MAX_POOL_2D" || m_type == "AVERAGE_POOL_2D")) {
        return "NHWC";
    } else if (name == "activation" && (m_type == "MAX_POOL_2D" || m_type == "AVERAGE_POOL_2D")) {
        return EnumNameActivationFunctionType(this->get_attribute(&tflite::Pool2DOptions::fused_activation_function));
    } else if (name == "weights_format" && m_type == "FULLY_CONNECTED") {
        return static_cast<int8_t>(this->get_attribute(&tflite::FullyConnectedOptions::weights_format));
    } else if (name == "keep_num_dims" && m_type == "FULLY_CONNECTED") {
        return this->get_attribute(&tflite::FullyConnectedOptions::keep_num_dims);
    } else if (name == "fused_activation_function" && m_type == "FULLY_CONNECTED") {
        return std::string(EnumNameActivationFunctionType(
            this->get_attribute(&tflite::FullyConnectedOptions::fused_activation_function)));
    } else if (name == "fused_activation_function" && m_type == "ADD") {
        return std::string(
            EnumNameActivationFunctionType(this->get_attribute(&tflite::AddOptions::fused_activation_function)));
    } else if (name == "fused_activation_function" && m_type == "DIV") {
        return std::string(
            EnumNameActivationFunctionType(this->get_attribute(&tflite::DivOptions::fused_activation_function)));
    } else if (name == "fused_activation_function" && m_type == "MUL") {
        return std::string(
            EnumNameActivationFunctionType(this->get_attribute(&tflite::MulOptions::fused_activation_function)));
    } else if (name == "fused_activation_function" && m_type == "SUB") {
        return std::string(
            EnumNameActivationFunctionType(this->get_attribute(&tflite::SubOptions::fused_activation_function)));
    } else if (name == "strides" && m_type == "TRANSPOSE_CONV") {
        return std::vector<int64_t>{1,
                                    this->get_attribute(&tflite::TransposeConvOptions::stride_h),
                                    this->get_attribute(&tflite::TransposeConvOptions::stride_w),
                                    1};
    } else if (name == "padding" && m_type == "TRANSPOSE_CONV") {
        return std::string(EnumNamePadding(this->get_attribute(&tflite::TransposeConvOptions::padding)));
    } else if (name == "data_format" && m_type == "TRANSPOSE_CONV") {
        return "NHWC";
    } else if (name == "dilations" && m_type == "TRANSPOSE_CONV") {
        return std::vector<int64_t>{1, 1, 1, 1};
    } else if (name == "keep_dims" &&
               (m_type == "MEAN" || m_type == "REDUCE_ALL" || m_type == "REDUCE_ANY" || m_type == "REDUCE_MAX" ||
                m_type == "REDUCE_MIN" || m_type == "REDUCE_PROD" || m_type == "SUM")) {
        return this->get_attribute(&tflite::ReducerOptions::keep_dims);
    } else if (name == "approximate" && m_type == "GELU") {
        bool has_attribute = this->has_attribute(&tflite::GeluOptions::approximate);
        if (has_attribute) {
            return this->get_attribute(&tflite::GeluOptions::approximate);
        } else {
            return {};
        }
    } else if (name == "exclusive" && m_type == "CUMSUM") {
        bool has_attribute = this->has_attribute(&tflite::CumsumOptions::exclusive);
        if (has_attribute) {
            return this->get_attribute(&tflite::CumsumOptions::exclusive);
        } else {
            return {};
        }
    } else if (name == "reverse" && m_type == "CUMSUM") {
        bool has_attribute = this->has_attribute(&tflite::CumsumOptions::reverse);
        if (has_attribute) {
            return this->get_attribute(&tflite::CumsumOptions::reverse);
        } else {
            return {};
        }
    }

    // For STABLEHLO_COMPOSITE, look up unknown attributes in composite_attributes FlexBuffer.
    // Missing keys return empty ov::Any (not an error) — callers must use the two-argument
    // get_attribute(name, default) overload for optional attributes, matching the custom_options
    // contract below.
    if (m_type == "STABLEHLO_COMPOSITE") {
        const auto opts = m_node_def->builtin_options_2_as<tflite::StableHLOCompositeOptions>();
        if (opts != nullptr) {
            const auto attrs = opts->composite_attributes();
            // Only FLEXBUFFERS is defined in the schema today; bail out instead of
            // misinterpreting bytes if a future format is encountered.
            FRONT_END_GENERAL_CHECK(opts->composite_attributes_format() == tflite::CustomOptionsFormat_FLEXBUFFERS,
                                    "Unsupported composite_attributes_format for STABLEHLO_COMPOSITE op");
            if (attrs != nullptr) {
                const flexbuffers::Map& m = flexbuffers::GetRoot(attrs->Data(), attrs->size()).AsMap();
                return get_value_as_ov_any(m[name]);
            }
        }
        return {};
    }

    const auto opts = m_node_def->custom_options();
    if (opts == nullptr)
        return {};
    const flexbuffers::Map& m = flexbuffers::GetRoot(opts->Data(), opts->size()).AsMap();
    return get_value_as_ov_any(m[name]);
}

TensorMetaInfo DecoderFlatBuffer::get_input_tensor_info(size_t idx) const {
    FRONT_END_GENERAL_CHECK(idx < get_input_size(), "Requested input is out-of-range");
    const auto& tensor_info = m_input_info.at(idx);
    return extract_tensor_meta_info(tensor_info);
}

TensorMetaInfo DecoderFlatBuffer::get_output_tensor_info(size_t idx) const {
    FRONT_END_GENERAL_CHECK(idx < get_output_size(), "Requested output is out-of-range");
    const auto& tensor_info = m_output_info.at(idx);
    return extract_tensor_meta_info(tensor_info);
}

DecoderFlatBufferTensors::DecoderFlatBufferTensors(const TensorInfo& tensor_info, int64_t input_idx, int64_t output_idx)
    : m_input_idx(input_idx),
      m_output_idx(output_idx) {
    m_tensor_meta_info = extract_tensor_meta_info(tensor_info);
};

}  // namespace ov::frontend::tensorflow_lite
