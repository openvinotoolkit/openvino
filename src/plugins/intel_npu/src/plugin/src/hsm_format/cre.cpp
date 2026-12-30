// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/cre.hpp"

#include <algorithm>
#include <functional>

#include "hsm_format/isection.hpp"

#define CRE_ASSERT(...) OPENVINO_ASSERT_HELPER(::intel_npu::InvalidCRE, ::ov::AssertFailure::default_msg, __VA_ARGS__)

namespace {

using namespace intel_npu;

constexpr char OPERAND_AND_SPECIAL_TOKEN_SEPARATOR = '.';
constexpr char SECTION_TYPE_AND_INSTANCE_SEPARATOR = '_';

// Warning: do not change these. Doing so may break compatibility
constexpr std::string_view AND_TOKEN_NAME = "AND";
constexpr std::string_view OR_TOKEN_NAME = "OR";
constexpr std::string_view NOT_TOKEN_NAME = "NOT";
constexpr std::string_view OPEN_TOKEN_NAME = "OPEN";
constexpr std::string_view CLOSE_TOKEN_NAME = "CLOSE";

constexpr std::string_view UNSUPPORTED_COMPATIBILITY_CHECK_MESSAGE = "Unsupported \"ov::CompatibilityCheck\" value";
constexpr std::string_view CRE_UNEXPECTED_END_MESSAGE = "The CRE ended unexpectedly";

constexpr size_t EVALUATION_DEPTH_LIMIT = 128;

std::string compatibility_check_to_string(const ov::CompatibilityCheck value) {
    switch (value) {
    case ov::CompatibilityCheck::SUPPORTED:
        return "SUPPORTED";
    case ov::CompatibilityCheck::UNSUPPORTED:
        return "UNSUPPORTED";
    case ov::CompatibilityCheck::NOT_APPLICABLE:
        return "NOT_APPLICABLE";
    default:
        OPENVINO_THROW("Unsupported compatiblity check value");
    }
}

bool is_close_special_token(const std::shared_ptr<CREToken>& candidate) {
    const auto special_token = std::dynamic_pointer_cast<CRESpecialToken>(candidate);
    return special_token != nullptr && *special_token == CRE::CLOSE;
}

/**
 * @brief Logical AND function between two "compatibility check" data types
 * @details Consider:
 *   * ov::CompatibilityCheck::SUPPORTED = TRUE
 *   * ov::CompatibilityCheck::UNSUPPORTED = FALSE
 *   * ov::CompatibilityCheck::NOT_APPLICABLE = UNKNOWN
 *
 * Then:
 *   * TRUE AND TRUE = TRUE
 *   * TRUE AND FALSE = FALSE
 *   * TRUE AND UNKNOWN = UNKNOWN
 *   * FALSE AND FALSE = FALSE
 *   * FALSE AND UNKNOWN = FALSE
 *   * UNKNOWN AND UNKNOWN = UNKNOWN
 * @note This is an application of three-valued logic
 */
ov::CompatibilityCheck and_function(const ov::CompatibilityCheck a, const ov::CompatibilityCheck b) {
    switch (a) {
    case ov::CompatibilityCheck::SUPPORTED: {
        switch (b) {
        case ov::CompatibilityCheck::SUPPORTED:
            return ov::CompatibilityCheck::SUPPORTED;
        case ov::CompatibilityCheck::UNSUPPORTED:
            return ov::CompatibilityCheck::UNSUPPORTED;
        case ov::CompatibilityCheck::NOT_APPLICABLE:
            return ov::CompatibilityCheck::NOT_APPLICABLE;
        default:
            OPENVINO_THROW(UNSUPPORTED_COMPATIBILITY_CHECK_MESSAGE);
        }
    }
    case ov::CompatibilityCheck::UNSUPPORTED: {
        switch (b) {
        case ov::CompatibilityCheck::SUPPORTED:
            return ov::CompatibilityCheck::UNSUPPORTED;
        case ov::CompatibilityCheck::UNSUPPORTED:
            return ov::CompatibilityCheck::UNSUPPORTED;
        case ov::CompatibilityCheck::NOT_APPLICABLE:
            return ov::CompatibilityCheck::UNSUPPORTED;
        default:
            OPENVINO_THROW(UNSUPPORTED_COMPATIBILITY_CHECK_MESSAGE);
        }
    }
    case ov::CompatibilityCheck::NOT_APPLICABLE: {
        switch (b) {
        case ov::CompatibilityCheck::SUPPORTED:
            return ov::CompatibilityCheck::NOT_APPLICABLE;
        case ov::CompatibilityCheck::UNSUPPORTED:
            return ov::CompatibilityCheck::UNSUPPORTED;
        case ov::CompatibilityCheck::NOT_APPLICABLE:
            return ov::CompatibilityCheck::NOT_APPLICABLE;
        default:
            OPENVINO_THROW(UNSUPPORTED_COMPATIBILITY_CHECK_MESSAGE);
        }
    }
    default: {
        OPENVINO_THROW(UNSUPPORTED_COMPATIBILITY_CHECK_MESSAGE);
    }
    }
}

/**
 * @brief Logical OR function between two "compatibility check" data types
 * @details Consider:
 *   * ov::CompatibilityCheck::SUPPORTED = TRUE
 *   * ov::CompatibilityCheck::UNSUPPORTED = FALSE
 *   * ov::CompatibilityCheck::NOT_APPLICABLE = UNKNOWN
 *
 * Then:
 *   * TRUE OR TRUE = TRUE
 *   * TRUE OR FALSE = TRUE
 *   * TRUE OR UNKNOWN = TRUE
 *   * FALSE OR FALSE = FALSE
 *   * FALSE OR UNKNOWN = UNKNOWN
 *   * UNKNOWN OR UNKNOWN = UNKNOWN
 * @note This is an application of three-valued logic
 */
ov::CompatibilityCheck or_function(const ov::CompatibilityCheck a, const ov::CompatibilityCheck b) {
    switch (a) {
    case ov::CompatibilityCheck::SUPPORTED: {
        switch (b) {
        case ov::CompatibilityCheck::SUPPORTED:
            return ov::CompatibilityCheck::SUPPORTED;
        case ov::CompatibilityCheck::UNSUPPORTED:
            return ov::CompatibilityCheck::SUPPORTED;
        case ov::CompatibilityCheck::NOT_APPLICABLE:
            return ov::CompatibilityCheck::SUPPORTED;
        default:
            OPENVINO_THROW(UNSUPPORTED_COMPATIBILITY_CHECK_MESSAGE);
        }
    }
    case ov::CompatibilityCheck::UNSUPPORTED: {
        switch (b) {
        case ov::CompatibilityCheck::SUPPORTED:
            return ov::CompatibilityCheck::SUPPORTED;
        case ov::CompatibilityCheck::UNSUPPORTED:
            return ov::CompatibilityCheck::UNSUPPORTED;
        case ov::CompatibilityCheck::NOT_APPLICABLE:
            return ov::CompatibilityCheck::NOT_APPLICABLE;
        default:
            OPENVINO_THROW(UNSUPPORTED_COMPATIBILITY_CHECK_MESSAGE);
        }
    }
    case ov::CompatibilityCheck::NOT_APPLICABLE: {
        switch (b) {
        case ov::CompatibilityCheck::SUPPORTED:
            return ov::CompatibilityCheck::SUPPORTED;
        case ov::CompatibilityCheck::UNSUPPORTED:
            return ov::CompatibilityCheck::NOT_APPLICABLE;
        case ov::CompatibilityCheck::NOT_APPLICABLE:
            return ov::CompatibilityCheck::NOT_APPLICABLE;
        default:
            OPENVINO_THROW(UNSUPPORTED_COMPATIBILITY_CHECK_MESSAGE);
        }
    }
    default: {
        OPENVINO_THROW(UNSUPPORTED_COMPATIBILITY_CHECK_MESSAGE);
    }
    }
}

/**
 * @brief Logical NOT function applied on a "compatibility check" data type
 * @details Consider:
 *   * ov::CompatibilityCheck::SUPPORTED = TRUE
 *   * ov::CompatibilityCheck::UNSUPPORTED = FALSE
 *   * ov::CompatibilityCheck::NOT_APPLICABLE = UNKNOWN
 *
 * Then:
 *   * NOT TRUE = FALSE
 *   * NOT FALSE = TRUE
 *   * NOT UNKNOWN = UNKNOWN
 * @note This is an application of three-valued logic
 */
ov::CompatibilityCheck not_function(const ov::CompatibilityCheck a) {
    switch (a) {
    case ov::CompatibilityCheck::SUPPORTED:
        return ov::CompatibilityCheck::UNSUPPORTED;
    case ov::CompatibilityCheck::UNSUPPORTED:
        return ov::CompatibilityCheck::SUPPORTED;
    case ov::CompatibilityCheck::NOT_APPLICABLE:
        return ov::CompatibilityCheck::NOT_APPLICABLE;
    default:
        OPENVINO_THROW(UNSUPPORTED_COMPATIBILITY_CHECK_MESSAGE);
    }
}

/**
 * @note This function exists only to make the CRE evaluation function more compact
 * @returns The second argument
 */
ov::CompatibilityCheck first_operand_function(const ov::CompatibilityCheck /*a*/, const ov::CompatibilityCheck b) {
    return b;
}

ov::CompatibilityCheck bool_to_compatibility_check(const bool a) {
    return a ? ov::CompatibilityCheck::SUPPORTED : ov::CompatibilityCheck::UNSUPPORTED;
}

/**
 * @warning Do not modify the string values. These values are stored as part of the CRE within the blob's runtime
 * requirements. Changing these may break compatibility.
 */
std::shared_ptr<CREToken> cre_special_token_from_string(const std::string_view token) {
    if (token == AND_TOKEN_NAME) {
        return CRE::AND_PTR;
    }
    if (token == OR_TOKEN_NAME) {
        return CRE::OR_PTR;
    }
    if (token == OPEN_TOKEN_NAME) {
        return CRE::OPEN_PTR;
    }
    if (token == CLOSE_TOKEN_NAME) {
        return CRE::CLOSE_PTR;
    }
    if (token == NOT_TOKEN_NAME) {
        return CRE::NOT_PTR;
    }
    return nullptr;
}

bool are_expressions_equal(const std::vector<std::shared_ptr<CREToken>>& expression1,
                           const std::vector<std::shared_ptr<CREToken>>& expression2) {
    if (expression1.size() != expression2.size()) {
        return false;
    }

    for (size_t token_index = 0; token_index < expression1.size(); ++token_index) {
        if (is_section_type(expression1.at(token_index))) {
            if (!is_section_type(expression2.at(token_index))) {
                return false;
            }

            const SectionType this_type = *std::dynamic_pointer_cast<SectionType>(expression1.at(token_index));
            const SectionType other_type = *std::dynamic_pointer_cast<SectionType>(expression2.at(token_index));
            if (this_type != other_type) {
                return false;
            }

            continue;
        }

        if (is_section_id(expression1.at(token_index))) {
            if (!is_section_id(expression2.at(token_index))) {
                return false;
            }

            const SectionID this_id = *std::dynamic_pointer_cast<SectionID>(expression1.at(token_index));
            const SectionID other_id = *std::dynamic_pointer_cast<SectionID>(expression2.at(token_index));
            if (this_id != other_id) {
                return false;
            }

            continue;
        }

        OPENVINO_ASSERT(is_cre_special_token(expression1.at(token_index)), "Encountered an unknown type of CRE token");

        if (!is_cre_special_token(expression2.at(token_index))) {
            return false;
        }

        const CRESpecialToken this_token = *std::dynamic_pointer_cast<CRESpecialToken>(expression1.at(token_index));
        const CRESpecialToken other_token = *std::dynamic_pointer_cast<CRESpecialToken>(expression2.at(token_index));
        if (this_token != other_token) {
            return false;
        }
    }

    return true;
}

/**
 * @brief Checks whether the given expression contains at least one binary operator token (AND or OR)
 */
bool has_binary_operator(const std::vector<std::shared_ptr<CREToken>>& expression) {
    return std::any_of(expression.begin(), expression.end(), [](const std::shared_ptr<CREToken>& token) {
        const auto special_token = std::dynamic_pointer_cast<CRESpecialToken>(token);
        if (special_token == nullptr) {
            return false;
        }
        return *special_token == *CRE::AND_PTR || *special_token == *CRE::OR_PTR;
    });
}

}  // namespace

namespace intel_npu {

void InvalidCRE::create(const char* file,
                        int line,
                        const char* check_string,
                        const std::string& context_info,
                        const std::string& explanation) {
    throw InvalidCRE(make_what(file, line, check_string, context_info, explanation));
}

CRESpecialToken::CRESpecialToken(const CRESpecialTokenCode code) : m_code(code) {}

CRESpecialTokenCode CRESpecialToken::get_code() const {
    return m_code;
}

bool CRESpecialToken::operator==(const CRESpecialToken& other) const {
    return m_code == other.get_code();
}

bool CRESpecialToken::operator!=(const CRESpecialToken& other) const {
    return !(*this == other);
}

std::string CRESpecialToken::to_string() const {
    switch (m_code) {
    case CRESpecialTokenCode::AND: {
        return AND_TOKEN_NAME.data();
    }
    case CRESpecialTokenCode::OR: {
        return OR_TOKEN_NAME.data();
    }
    case CRESpecialTokenCode::OPEN: {
        return OPEN_TOKEN_NAME.data();
    }
    case CRESpecialTokenCode::CLOSE: {
        return CLOSE_TOKEN_NAME.data();
    }
    case CRESpecialTokenCode::NOT: {
        return NOT_TOKEN_NAME.data();
    }
    default: {
        OPENVINO_THROW("Unknown CRE special token");
    }
    }
}

bool is_cre_special_token(const std::shared_ptr<CREToken>& candidate) {
    return std::dynamic_pointer_cast<CRESpecialToken>(candidate) != nullptr;
}

CRE::CRE() : m_logger("CRE", Logger::global().level()) {}

CRE::CRE(const std::vector<std::shared_ptr<CREToken>>& subexpression) : m_logger("CRE", Logger::global().level()) {
    if (!subexpression.empty()) {
        CRE_ASSERT(is_expression_valid(subexpression), "Received an invalid subexpression");
        m_subexpressions.push_back(subexpression);
    }
}

bool CRE::subexpression_already_registered(const std::vector<std::shared_ptr<CREToken>>& subexpression) const {
    for (const std::vector<std::shared_ptr<CREToken>>& registered_subexpression : m_subexpressions) {
        // Can't compare directly since these are pointers and we are interested in comparing contents. The
        // "CRE::operator==" does compare the contents alone.
        if (are_expressions_equal(subexpression, registered_subexpression)) {
            return true;
        }
    }

    return false;
}

void CRE::append_to_expression(const std::shared_ptr<CREToken> requirement_token) {
    CRE_ASSERT(is_section_type(requirement_token), "Invalid subexpression");

    const std::vector<std::shared_ptr<CREToken>> subexpression{requirement_token};
    if (subexpression_already_registered(subexpression)) {
        m_logger.trace("CREToken %s was already registered", requirement_token->to_string().data());
        return;
    }

    m_subexpressions.push_back(subexpression);
    m_logger.trace("Appended token %s", requirement_token->to_string().data());
}

void CRE::append_to_expression(const std::vector<std::shared_ptr<CREToken>>& subexpression) {
    if (subexpression.empty()) {
        return;
    }

    // Brackets are not required if the subexpression is the first one or if the subexpression has no binary
    // operator. Otherwise, add brackets to ensure the correct order of evaluation.
    const bool requires_brackets = !m_subexpressions.empty() && has_binary_operator(subexpression);
    std::vector<std::shared_ptr<CREToken>> subexpression_to_store;
    if (requires_brackets) {
        subexpression_to_store.reserve(subexpression.size() + 2);
        subexpression_to_store.push_back(CRE::OPEN_PTR);
        subexpression_to_store.insert(subexpression_to_store.end(), subexpression.begin(), subexpression.end());
        subexpression_to_store.push_back(CRE::CLOSE_PTR);
    } else {
        subexpression_to_store = subexpression;
    }

    // Validate the exact form that gets stored (brackets increase the depth). All stored subexpressions being valid
    // guarantees the whole expression is valid, so it need not be validated again (e.g. in "to_string").
    CRE_ASSERT(is_expression_valid(subexpression_to_store), "Received an invalid subexpression to append to the CRE");

    if (subexpression_already_registered(subexpression_to_store) ||
        (requires_brackets && subexpression_already_registered(subexpression))) {
        m_logger.trace("Subexpression already registered");
        return;
    }

    m_subexpressions.push_back(std::move(subexpression_to_store));
    m_logger.trace("Appended a subexpression");
}

size_t CRE::get_expression_length() const {
    if (m_subexpressions.empty()) {
        return 0;
    }

    size_t result = 0;
    for (const std::vector<std::shared_ptr<CREToken>>& subexpression : m_subexpressions) {
        result += subexpression.size();
    }

    // The "AND"s between subexpressions
    result += m_subexpressions.size() - 1;
    return result;
}

std::vector<std::shared_ptr<CREToken>> CRE::get_expression() const {
    if (m_subexpressions.empty()) {
        return {};
    }

    std::vector<std::shared_ptr<CREToken>> expression;
    size_t index = 0;
    for (const std::vector<std::shared_ptr<CREToken>>& subexpression : m_subexpressions) {
        if (index++ != 0) {
            // All subexpressions at depth level 0 are stitched together using ANDs by convention
            expression.push_back(CRE::AND_PTR);
        }
        expression.insert(expression.end(), subexpression.begin(), subexpression.end());
    }

    return expression;
}

bool CRE::empty() const {
    return m_subexpressions.empty();
}

bool CRE::operator==(const CRE& other) const {
    const std::vector<std::shared_ptr<CREToken>> this_expression = get_expression();
    const std::vector<std::shared_ptr<CREToken>> other_expression = other.get_expression();
    return are_expressions_equal(this_expression, other_expression);
}

bool CRE::operator!=(const CRE& other) const {
    return !(*this == other);
}

bool CRE::is_expression_valid(const std::vector<std::shared_ptr<CREToken>>& expression) const {
    m_logger.debug("Verifying the correctness of a (sub)expression");
    if (expression.empty()) {
        return true;
    }

    try {
        std::vector<std::shared_ptr<CREToken>>::const_iterator expression_iterator = expression.begin();
        const std::vector<std::shared_ptr<CREToken>>::const_iterator expression_end = expression.end();

        std::unordered_map<SectionType, bool> type_evaluation_results;
        std::unordered_map<SectionID, ov::CompatibilityCheck> instance_evaluation_results;

        // Force all evaluations to thorougly check the expression
        evaluate(expression_iterator,
                 expression_end,
                 {},
                 {},
                 type_evaluation_results,
                 instance_evaluation_results,
                 Delimiter::SIZE,
                 false,
                 true);
        CRE_ASSERT(expression_iterator == expression.end());
        return true;
    } catch (const InvalidCRE&) {
        return false;
    }
}

void CRE::advance_iterator(std::vector<std::shared_ptr<CREToken>>::const_iterator& expression_iterator,
                           const std::vector<std::shared_ptr<CREToken>>::const_iterator& expression_end) const {
    CRE_ASSERT(expression_iterator != expression_end, CRE_UNEXPECTED_END_MESSAGE);
    expression_iterator++;
}

bool CRE::end_condition(const std::vector<std::shared_ptr<CREToken>>::const_iterator& expression_iterator,
                        const std::vector<std::shared_ptr<CREToken>>::const_iterator& expression_end,
                        const Delimiter end_delimiter) const {
    switch (end_delimiter) {
    case Delimiter::PARENTHESIS: {
        CRE_ASSERT(expression_iterator != expression_end, CRE_UNEXPECTED_END_MESSAGE);
        return is_close_special_token(*expression_iterator);
    }
    case Delimiter::SIZE:
        return expression_iterator == expression_end;
    default:
        // This is a logic error, not an "invalid CRE" one
        OPENVINO_THROW("Received an unknown value for the end condition delimiter");
    }
}

ov::CompatibilityCheck CRE::evaluate(
    std::vector<std::shared_ptr<CREToken>>::const_iterator& expression_iterator,
    const std::vector<std::shared_ptr<CREToken>>::const_iterator& expression_end,
    const std::unordered_map<SectionType, std::shared_ptr<ISectionTypeEvaluator>>& section_type_evaluators,
    const std::unordered_map<SectionID, SingleSectionInstanceEvaluator>& section_instance_evaluators,
    std::unordered_map<SectionType, bool>& type_evaluation_results,
    std::unordered_map<SectionID, ov::CompatibilityCheck>& instance_evaluation_results,
    const Delimiter end_delimiter,
    const bool skip_all_evaluations,
    const bool force_all_evaluations,
    const size_t current_depth) const {
    OPENVINO_ASSERT(current_depth < EVALUATION_DEPTH_LIMIT,
                    "Depth limit reached. The CRE may contain too many open brackets.");

    std::function<ov::CompatibilityCheck(ov::CompatibilityCheck, ov::CompatibilityCheck)> logical_function =
        first_operand_function;
    ov::CompatibilityCheck result(ov::CompatibilityCheck::SUPPORTED);
    // Indicates the current operand was preceded by a NOT, so negation should be applied on the result
    bool negate = false;
    // Indicates an operand has been processed, so another operator should follow before another operand
    bool expect_binary_operator = false;
    bool at_least_one_iteration = false;
    // E.g. TRUE OR ? always evaluates to TRUE, so "?" should be skipped. This flag is used to remember that
    bool skip_next_evaluation = false;
    ov::CompatibilityCheck subexpression_result;

    while (!end_condition(expression_iterator, expression_end, end_delimiter)) {
        m_logger.trace("evaluate: the current token is %s", (*expression_iterator)->to_string().data());

        CRE_ASSERT(!is_section_id(*expression_iterator), "Unexpected section ID token");
        CRE_ASSERT(!is_close_special_token(*expression_iterator),
                   "Found a closed parenthesis without any matching open token");

        at_least_one_iteration = true;

        if (is_section_type(*expression_iterator)) {
            CRE_ASSERT(!expect_binary_operator, "An operand was found when a binary operator was expected");
            expect_binary_operator = true;  // An operand should be followed by a binary operator

            if (force_all_evaluations || (!skip_all_evaluations && !skip_next_evaluation)) {
                const auto section_type = std::dynamic_pointer_cast<SectionType>(*expression_iterator);

                type_evaluation_results[*section_type] = *section_type == SectionTypeCode::UNKNOWN ? false
                                                         : section_type_evaluators.contains(*section_type)
                                                             ? section_type_evaluators.at(*section_type)->get_result()
                                                             : true;
                ov::CompatibilityCheck operand = bool_to_compatibility_check(type_evaluation_results.at(*section_type));
                m_logger.trace("Section type %s evaluated to %s",
                               section_type->to_string().data(),
                               compatibility_check_to_string(operand).data());

                // Look for a section ID after the section type token
                advance_iterator(expression_iterator, expression_end);

                if (expression_iterator != expression_end && is_section_id(*expression_iterator)) {
                    // Found a section ID; there's no point in evaluating it if its section type is unsupported
                    if (operand != ov::CompatibilityCheck::UNSUPPORTED) {
                        const auto section_id = std::dynamic_pointer_cast<SectionID>(*expression_iterator);
                        CRE_ASSERT(section_id, "Expected a section ID token to follow the section type", *section_type);

                        instance_evaluation_results[*section_id] =
                            section_instance_evaluators.contains(*section_id)
                                ? section_instance_evaluators.at(*section_id).get_result()
                                : ov::CompatibilityCheck::SUPPORTED;
                        operand = instance_evaluation_results.at(*section_id);

                        m_logger.trace("Section ID %s evaluated to %s",
                                       section_id->to_string().data(),
                                       compatibility_check_to_string(operand).data());
                    }
                } else {
                    --expression_iterator;
                }

                operand = negate ? not_function(operand) : operand;

                result = logical_function(result, operand);
            } else {
                // The evaluation of the section type was skipped. Check if a section ID followed the type, and, if so,
                // skip that as well.
                advance_iterator(expression_iterator, expression_end);
                if (expression_iterator == expression_end || !is_section_id(*expression_iterator)) {
                    --expression_iterator;
                }
            }

            negate = false;
            advance_iterator(expression_iterator, expression_end);
            continue;
        }

        // The only remaining case is the "CRE special token" one
        const auto special_token = std::dynamic_pointer_cast<CRESpecialToken>(*expression_iterator);
        OPENVINO_ASSERT(special_token, "Unexpected token; expected a CRE special one");  // Logic error

        switch (special_token->get_code()) {
        case CRESpecialTokenCode::NOT:
            CRE_ASSERT(!expect_binary_operator, "A \"NOT\" token was found when a binary operator was expected");
            negate = !negate;
            break;
        case CRESpecialTokenCode::OPEN:
            CRE_ASSERT(!expect_binary_operator, "An open parenthesis was found when a binary operator was expected");
            // A subexpression is also an operand, and it should be followed by an operator before another operand
            expect_binary_operator = true;

            advance_iterator(expression_iterator, expression_end);
            // If the evaluation of the current operand is useless, then all children operands following this one are
            // also useless
            subexpression_result = evaluate(expression_iterator,
                                            expression_end,
                                            section_type_evaluators,
                                            section_instance_evaluators,
                                            type_evaluation_results,
                                            instance_evaluation_results,
                                            Delimiter::PARENTHESIS,
                                            skip_all_evaluations || skip_next_evaluation,
                                            force_all_evaluations,
                                            current_depth + 1);
            CRE_ASSERT(is_close_special_token(*expression_iterator),
                       "Expected a closed parenthesis token during CRE evaluation. Received: ",
                       *expression_iterator);

            subexpression_result = negate ? not_function(subexpression_result) : subexpression_result;
            negate = false;

            result = logical_function(result, subexpression_result);
            break;
        case CRESpecialTokenCode::AND:
            CRE_ASSERT(expect_binary_operator, "A binary operator was found when an operand was expected");
            expect_binary_operator = false;  // A binary operator should not be followed by another binary op

            logical_function = and_function;
            // No point in evaluating the next operand if the previous one yielded "false"
            skip_next_evaluation = result == ov::CompatibilityCheck::UNSUPPORTED ? true : false;
            break;
        case CRESpecialTokenCode::OR:
            CRE_ASSERT(expect_binary_operator, "A binary operator was found when an operand was expected");
            expect_binary_operator = false;  // A binary operator should not be followed by another binary op

            logical_function = or_function;
            // No point in evaluating the next operand if the previous one yielded "true"
            skip_next_evaluation = result == ov::CompatibilityCheck::SUPPORTED ? true : false;
            break;
        default:
            OPENVINO_THROW("Unexpected CRE special token");  // Logic error
            break;
        }

        advance_iterator(expression_iterator, expression_end);
    }

    CRE_ASSERT(at_least_one_iteration, "Empty subexpressions should not go through this function");
    CRE_ASSERT(expect_binary_operator,
               "The CRE did not end with an operand. This means the final operator is missing its operand");

    return result;
}

RuntimeRequirementsEvaluationResult CRE::check_compatibility(
    const std::unordered_map<SectionType, std::shared_ptr<ISectionTypeEvaluator>>& section_type_evaluators,
    const std::unordered_map<SectionID, SingleSectionInstanceEvaluator>& section_instance_evaluators) const {
    m_logger.debug("Evaluating the CRE");
    if (m_subexpressions.empty()) {
        return {ov::CompatibilityCheck::SUPPORTED, {}, {}};
    }

    const std::vector<std::shared_ptr<CREToken>> expression = get_expression();
    std::vector<std::shared_ptr<CREToken>>::const_iterator expression_iterator = expression.begin();
    const std::vector<std::shared_ptr<CREToken>>::const_iterator expression_end = expression.end();
    std::unordered_map<SectionType, bool> type_evaluation_results;
    std::unordered_map<SectionID, ov::CompatibilityCheck> instance_evaluation_results;

    const ov::CompatibilityCheck result = evaluate(expression_iterator,
                                                   expression_end,
                                                   section_type_evaluators,
                                                   section_instance_evaluators,
                                                   type_evaluation_results,
                                                   instance_evaluation_results,
                                                   Delimiter::SIZE);
    CRE_ASSERT(expression_iterator == expression.end(), "CRE evaluation ended before parsing the whole expression");

    m_logger.debug("Expression evaluated to %d", result);
    return {result, type_evaluation_results, instance_evaluation_results};
}

std::string CRE::to_string() const {
    // No validation required here: each subexpression is validated when it is added to the CRE, and stitching valid
    // subexpressions together using "AND"s yields a valid expression.
    const std::vector<std::shared_ptr<CREToken>> expression = get_expression();
    std::string result("");

    bool is_first_token = true;
    for (const std::shared_ptr<CREToken>& token : expression) {
        if (is_section_type(token)) {
            if (!is_first_token) {
                result += OPERAND_AND_SPECIAL_TOKEN_SEPARATOR;
            }
            is_first_token = false;
        } else if (is_cre_special_token(token)) {
            if (!is_first_token) {
                result += OPERAND_AND_SPECIAL_TOKEN_SEPARATOR;
            }
            is_first_token = false;
        } else {
            // Last case remaining: the token is a section ID following a section type
            OPENVINO_ASSERT(!is_first_token);
            result += SECTION_TYPE_AND_INSTANCE_SEPARATOR;
        }

        result += token->to_string();
    }

    m_logger.debug("Converted the CRE to string. Result: %s", result.data());

    return result;
}

CRE CRE::from_string(const std::string_view cre) {
    Logger logger("CRE::from_string", Logger::global().level());
    logger.debug("Converting the string CRE \"%s\" to internal tokens", std::string(cre).data());
    if (cre.empty()) {
        return CRE();
    }

    std::vector<std::shared_ptr<CREToken>> expression;
    std::string_view remaining = cre;

    while (true) {
        const size_t dot_location = remaining.find(OPERAND_AND_SPECIAL_TOKEN_SEPARATOR);
        const std::string_view token_string = remaining.substr(0, dot_location);
        logger.trace("Parsing the token %s", std::string(token_string).data());

        const std::shared_ptr<CREToken> special_token = cre_special_token_from_string(token_string);
        if (special_token) {
            expression.push_back(special_token);
        } else {
            // The current substring should have one of two forms: "<section type name>" or "<section type name>_<id>"
            const auto [section_type, section_id] = section_type_and_id_from_string(token_string);
            expression.push_back(std::make_shared<SectionType>(section_type));
            if (section_id.has_value()) {
                expression.push_back(std::make_shared<SectionID>(section_id.value()));
            }
        }

        if (dot_location == std::string_view::npos) {
            break;
        }
        remaining = remaining.substr(dot_location + 1);
        CRE_ASSERT(!remaining.empty(), "Trailing dot found while parsing the cre \"", cre, "\"");
    }

    return CRE(expression);
}

}  // namespace intel_npu
