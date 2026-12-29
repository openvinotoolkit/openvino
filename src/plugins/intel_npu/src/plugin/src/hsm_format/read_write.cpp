// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/read_write.hpp"

#include "intel_npu/common/itt.hpp"
#include "openvino/runtime/hsm_deferred_writer.hpp"

using namespace intel_npu;

namespace {

constexpr std::string_view PARSE_FAILURE_MESSAGE = "Failed to parse the mandatory section ";
constexpr std::string_view OPTIONAL_SECTION_PARSING_FAILED_MESSAGE = "The parsing of optional section %s has failed.";
constexpr std::string_view ADD_SECTION_FAILURE_MESSAGE = "Failed to add the following section: ";

const ov::runtime::hsm::SectionTag RUNTIME_REQUIREMENTS_TAG =
    ov::runtime::hsm::SectionTag::make(static_cast<uint32_t>(SectionTypeCode::RUNTIME_REQUIREMENTS), false);

/**
 * @brief Converts the tag reserved bytes corresponding to a manifest entry to the section ID value it encodes.
 * @note By convention, only the first two bytes correspond to the section id.
 */
SectionID tag_reserved_bytes_to_section_id(const std::array<uint8_t, 4>& reserved_bytes) {
    return SectionID(reserved_bytes.at(0) + (reserved_bytes.at(1) << 8));
}

/**
 * @brief Builds a section tag (reserved bytes included) for the specified section.
 * @details The tag alone is the value of the section type. The first two bytes of the reserved bytes array are used to
 * store the section ID. The last two remain unused.
 */
ov::runtime::hsm::SectionTagReserved build_section_tag(const std::shared_ptr<ISection>& section) {
    const SectionID id = section->get_id().value();

    const ov::runtime::hsm::SectionTag tag =
        ov::runtime::hsm::SectionTag::make(static_cast<uint32_t>(section->get_type().get_code()), section->is_inline());
    std::array<uint8_t, 4> reserved_bytes{static_cast<uint8_t>(static_cast<uint8_t>(id.get_value()) & 0xFF),
                                          static_cast<uint8_t>(static_cast<uint8_t>(id.get_value() >> 8) & 0xFF),
                                          0,
                                          0};
    return ov::runtime::hsm::SectionTagReserved(tag, reserved_bytes);
}

size_t count_runtime_requirements_sections(const std::vector<ov::runtime::hsm::ManifestEntry>& manifest) {
    return static_cast<size_t>(std::count_if(manifest.begin(), manifest.end(), [](const auto& entry) {
        return entry.device == ov::runtime::hsm::npu_device_id &&
               entry.tag.id() == static_cast<uint32_t>(SectionTypeCode::RUNTIME_REQUIREMENTS);
    }));
}

/**
 * @note The tag reserved bytes correspond to the section ID.
 */
std::array<uint8_t, 4> find_runtime_requirements_tag_reserved_bytes(
    const std::vector<ov::runtime::hsm::ManifestEntry>& manifest) {
    const auto manifest_entry_it = std::find_if(manifest.begin(), manifest.end(), [](const auto& entry) {
        return entry.device == ov::runtime::hsm::npu_device_id &&
               entry.tag.id() == static_cast<uint32_t>(SectionTypeCode::RUNTIME_REQUIREMENTS);
    });
    // We assume the sections count was validated prior to this
    OPENVINO_ASSERT(manifest_entry_it != manifest.end());
    return manifest_entry_it->tag_reserved;
}

std::optional<std::pair<RuntimeRequirements, RuntimeRequirementsEvaluationResult>>
parse_and_evaluate_runtime_requirements(
    ov::runtime::hsm::Reader& base_reader,
    const std::unordered_map<SectionType, ov::runtime::hsm::SectionDecoder<std::shared_ptr<ISection>>>& section_readers,
    const std::unordered_map<SectionType, std::shared_ptr<ISectionTypeEvaluator>>& type_evaluators,
    const std::unordered_map<SectionType, std::shared_ptr<ISectionInstanceEvaluator>>& instance_evaluators,
    const Logger& logger) {
    OPENVINO_ASSERT(section_readers.contains(SectionTypeCode::RUNTIME_REQUIREMENTS),
                    "No reader found for the runtime requirements section");

    const auto decode_result = base_reader.decode(
        ov::runtime::hsm::npu_device_id,
        ov::runtime::hsm::SectionTagReserved{RUNTIME_REQUIREMENTS_TAG,
                                             find_runtime_requirements_tag_reserved_bytes(base_reader.entries())},
        section_readers.at(SectionTypeCode::RUNTIME_REQUIREMENTS));

    if (!decode_result.has_value()) {
        logger.warning(
            "Failed to parse the runtime requirements of the compiled model. The NPU plugin is unable to "
            "determine whether or not the compiled model is compatible. Execution is not halted yet, but the "
            "run may fail in case of incompatibility.");
        return std::nullopt;
    }

    const auto runtime_requirements_section =
        std::dynamic_pointer_cast<RuntimeRequirementsSection>(decode_result.value());
    OPENVINO_ASSERT(runtime_requirements_section);

    RuntimeRequirements runtime_requirements = runtime_requirements_section->get_runtime_requirements();
    RuntimeRequirementsEvaluationResult evaluation_result =
        runtime_requirements.check_compatibility(type_evaluators, instance_evaluators);
    OPENVINO_ASSERT(evaluation_result.final_result != ov::CompatibilityCheck::UNSUPPORTED,
                    "The imported model is not compatible");
    logger.debug("Runtime requirements evaluation result: %s",
                 evaluation_result.final_result == ov::CompatibilityCheck::SUPPORTED ? "SUPPORTED" : "NOT_APPLICABLE");
    return std::make_pair(std::move(runtime_requirements), std::move(evaluation_result));
}

void parse_section(
    ov::runtime::hsm::Reader& base_reader,
    const std::unordered_map<SectionType, ov::runtime::hsm::SectionDecoder<std::shared_ptr<ISection>>>& section_readers,
    const ov::runtime::hsm::ManifestEntry& manifest_entry,
    HSMSectionsRegistry& registry,
    const SectionType& section_type,
    const SectionID& section_id,
    const bool is_mandatory,
    const std::string_view debug_name,
    const Logger& logger) {
    if (is_mandatory) {
        logger.trace("Parsing the mandatory section %s", debug_name.data());
        OPENVINO_ASSERT(section_readers.contains(section_type),
                        "No section reader found for mandatory section ",
                        debug_name);

        const std::optional<std::shared_ptr<ISection>> parsed_section =
            base_reader.decode(manifest_entry.device,
                               ov::runtime::hsm::SectionTagReserved{manifest_entry.tag, manifest_entry.tag_reserved},
                               section_readers.at(section_type));
        OPENVINO_ASSERT(parsed_section.has_value(), PARSE_FAILURE_MESSAGE, debug_name);
        registry.register_section(parsed_section.value(), section_id);
        return;
    }

    logger.trace("Parsing the optional section %s", debug_name.data());
    if (!section_readers.contains(section_type)) {
        logger.debug("No section reader found for optional section %s", debug_name.data());
        logger.debug(OPTIONAL_SECTION_PARSING_FAILED_MESSAGE.data(), debug_name.data());
        return;
    }

    const std::optional<std::shared_ptr<ISection>> parsed_section =
        base_reader.decode(manifest_entry.device,
                           ov::runtime::hsm::SectionTagReserved{manifest_entry.tag, manifest_entry.tag_reserved},
                           section_readers.at(section_type));
    if (parsed_section.has_value()) {
        registry.register_section(parsed_section.value(), section_id);
    } else {
        logger.debug(OPTIONAL_SECTION_PARSING_FAILED_MESSAGE.data(), debug_name.data());
    }
}

}  // namespace

namespace intel_npu::hsm {

std::tuple<HSMSectionsRegistry, std::optional<RuntimeRequirements>, std::optional<RuntimeRequirementsEvaluationResult>>
read_from(
    ov::runtime::hsm::Reader& base_reader,
    const std::unordered_map<SectionType, ov::runtime::hsm::SectionDecoder<std::shared_ptr<ISection>>>& section_readers,
    const std::unordered_map<SectionType, std::shared_ptr<ISectionTypeEvaluator>>& type_evaluators,
    const std::unordered_map<SectionType, std::shared_ptr<ISectionInstanceEvaluator>>& instance_evaluators) {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "hsm::read");
    const Logger logger("HSMReader", Logger::global().level());
    logger.debug("Parsing the HSM container");

    std::optional<RuntimeRequirements> runtime_requirements;
    std::optional<RuntimeRequirementsEvaluationResult> runtime_requirements_evaluation_result;
    const size_t n_runtime_requirements = count_runtime_requirements_sections(base_reader.entries());
    OPENVINO_ASSERT(n_runtime_requirements < 2, "Found more than one runtime requirements section");

    if (n_runtime_requirements) {
        const auto result = parse_and_evaluate_runtime_requirements(base_reader,
                                                                    section_readers,
                                                                    type_evaluators,
                                                                    instance_evaluators,
                                                                    logger);

        if (result.has_value()) {
            runtime_requirements = result->first;
            runtime_requirements_evaluation_result = result->second;
        }
    } else {
        logger.warning(
            "The runtime requirements section was not found within the manifest. Proceeding without performing any "
            "compatibility checks");
    }

    HSMSectionsRegistry registry;

    for (const ov::runtime::hsm::ManifestEntry& manifest_entry : base_reader.entries()) {
        if (!(manifest_entry.device == ov::runtime::hsm::npu_device_id ||
              manifest_entry.device == ov::runtime::hsm::any_device_id) ||
            manifest_entry.tag.id() == static_cast<uint32_t>(SectionTypeCode::RUNTIME_REQUIREMENTS)) {
            // Only common or NPU specific sections are supported. The runtime requirements were already parsed.
            continue;
        }

        const SectionType section_type(static_cast<SectionTypeCode>(manifest_entry.tag.id()));
        const SectionID section_id(tag_reserved_bytes_to_section_id(manifest_entry.tag_reserved));
        const std::string debug_name = section_type_and_id_to_string(section_type, section_id);

        logger.debug("Parsing the section %s", debug_name.data());

        if (!runtime_requirements_evaluation_result.has_value()) {
            // No runtime requirements found. All sections are considered optional
            parse_section(base_reader,
                          section_readers,
                          manifest_entry,
                          registry,
                          section_type,
                          section_id,
                          false,
                          debug_name,
                          logger);
            continue;
        }

        // How the section will be handled depends on the type & instance evaluators:
        //  * Case 1: evaluated & supported type, evaluated & supported instance - the section is mandatory. Execution
        //  halts if parsing the section fails.
        //  * Case 2: evaluated & supported type, evaluated & unsupported instance - the section is unsupported. It's
        //  parsing is skipped.
        //  * Case 3: evaluated & supported type, unevaluated (or "not applicable") instance - the section is optional.
        //  Execution will not halt upon failure of parsing.
        //  * Case 4: evaluated & unsupported type - the section is unsupported. It's parsing is skipped.
        //  * Case 5: unevaluated type, unevaluated instance - the section is optional. Execution will not halt upon
        //  failure of parsing.

        const std::optional<bool> type_evaluation_result =
            runtime_requirements_evaluation_result->type_evaluations.contains(section_type)
                ? std::make_optional(runtime_requirements_evaluation_result->type_evaluations.at(section_type))
                : std::nullopt;

        std::optional<bool> instance_evaluation_result;
        if (runtime_requirements_evaluation_result->instance_evaluations.contains(section_id)) {
            switch (runtime_requirements_evaluation_result->instance_evaluations.at(section_id)) {
            case ov::CompatibilityCheck::SUPPORTED: {
                instance_evaluation_result = true;
                break;
            }
            case ov::CompatibilityCheck::UNSUPPORTED: {
                instance_evaluation_result = false;
                break;
            }
            case ov::CompatibilityCheck::NOT_APPLICABLE: {
                // Keep it nullopt since we don't know whether or not it is supported
                break;
            }
            default:
                OPENVINO_THROW("Unknown ov::CompatibilityCheck value");
            }
        }

        if (type_evaluation_result.has_value() && type_evaluation_result.value()) {
            if (instance_evaluation_result.has_value() && instance_evaluation_result.value()) {
                // Case 1
                parse_section(base_reader,
                              section_readers,
                              manifest_entry,
                              registry,
                              section_type,
                              section_id,
                              true,
                              debug_name,
                              logger);
            } else if (instance_evaluation_result.has_value() && !instance_evaluation_result.value()) {
                // Case 2
                logger.debug("The parsing of section %s has been skipped. The section instance is not supported",
                             debug_name.data());
            } else {
                // Case 3
                logger.trace("The section instance %s was not evaluated or evaluated to unknown", debug_name.data());
                parse_section(base_reader,
                              section_readers,
                              manifest_entry,
                              registry,
                              section_type,
                              section_id,
                              false,
                              debug_name,
                              logger);
            }
        } else if (type_evaluation_result.has_value() && !type_evaluation_result.value()) {
            // Case 4
            logger.debug("The parsing of section %s has been skipped. The section type is not supported",
                         debug_name.data());
        } else {
            // Case 5
            logger.trace("The section type of %s was not evaluated", debug_name.data());
            parse_section(base_reader,
                          section_readers,
                          manifest_entry,
                          registry,
                          section_type,
                          section_id,
                          false,
                          debug_name,
                          logger);
        }
    }

    return std::make_tuple(registry, runtime_requirements, runtime_requirements_evaluation_result);
}

void write_to(std::ostream& stream, const HSMSectionsRegistry& hsm_sections_registry) {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "hsm::write");
    const Logger logger("HSMWriter", Logger::global().level());
    logger.debug("Writing into stream using the HSM format");

    auto deferred_writer = ov::runtime::hsm::DeferredWriter::open(stream);
    OPENVINO_ASSERT(deferred_writer.has_value(), "Cannot export in HSM format: the output stream must be seekable.");

    const auto runtime_requirements_section = hsm_sections_registry.build_runtime_requirements_section();
    OPENVINO_ASSERT(deferred_writer->add_section(ov::runtime::hsm::npu_device_id,
                                                 build_section_tag(runtime_requirements_section),
                                                 runtime_requirements_section,
                                                 runtime_requirements_section->get_alignment()),
                    "Failed to add the runtime requirements section");

    const std::vector<std::shared_ptr<ISection>>& write_queue = hsm_sections_registry.get_write_queue();
    for (const auto& section : write_queue) {
        OPENVINO_ASSERT(section->get_id().has_value());

        if (section->is_inline()) {
            if (!deferred_writer->add_section(ov::runtime::hsm::npu_device_id,
                                              build_section_tag(section),
                                              section->encode(),
                                              section->get_alignment())) {
                OPENVINO_THROW(ADD_SECTION_FAILURE_MESSAGE,
                               section_type_and_id_to_string(section->get_type(), section->get_id().value()));
            }
        } else {
            if (!deferred_writer->add_section(ov::runtime::hsm::npu_device_id,
                                              build_section_tag(section),
                                              section,
                                              section->get_alignment())) {
                OPENVINO_THROW(ADD_SECTION_FAILURE_MESSAGE,
                               section_type_and_id_to_string(section->get_type(), section->get_id().value()));
            }
        }
    }

    const auto error = deferred_writer->finalize();
    OPENVINO_ASSERT(!error, "HSM export failed: ", error.message());
}

}  // namespace intel_npu::hsm
