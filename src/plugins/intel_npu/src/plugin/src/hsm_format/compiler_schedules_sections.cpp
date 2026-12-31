// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/compiler_schedules_sections.hpp"

#include <inttypes.h>

#include "intel_npu/common/itt.hpp"
#include "intel_npu/compat_string_parser.hpp"
#include "intel_npu/utils/tensor_decryption.hpp"
#include "intel_npu/utils/utils.hpp"
#include "openvino/util/variant_visitor.hpp"

namespace {

using namespace intel_npu;

constexpr std::string_view INVALID_STATE_MESSAGE = "Invalid state";
constexpr std::string_view NEW_PAGE_ALIGNED_BUFFER_MESSAGE =
    "A new, page aligned buffer of size %zu has been allocated to host a compiled model";
constexpr std::string_view NULL_GRAPH_MESSAGE = "The section's code cannot operate on a null \"graph\" object";
constexpr size_t SIZE_OF_INIT_SCHEDULE_SIZE = sizeof(uint64_t);

constexpr size_t NUMBER_OF_INITS_SIZE = sizeof(uint16_t);
constexpr size_t MINIMUM_INIT_SCHEDULES_SECTION_SIZE = NUMBER_OF_INITS_SIZE;

const ov::runtime::hsm::SectionAlignment PAGE_ALIGNED_BEGINNING{ov::util::min_page_alignment, 1};

}  // namespace

namespace intel_npu {

ELFMainScheduleSection::ELFMainScheduleSection(
    const std::shared_ptr<IGraph>& graph,
    const std::function<std::string(const std::string&)>& encryption_callback)
    : ISection(SectionTypeCode::ELF_MAIN_SCHEDULE, PAGE_ALIGNED_BEGINNING),
      m_graph_or_schedule(graph),
      m_encryption_callback(encryption_callback),
      m_logger("ELFMainScheduleSection", Logger::global().level()) {
    OPENVINO_ASSERT(graph, NULL_GRAPH_MESSAGE);
    // All kinds of graphs are supported. The weightless graph is also a standard one by inheritance. The dynamic
    // schedule section is a decorator over ELFMainScheduleSection, so the kind can also be dynamic.
}

ELFMainScheduleSection::ELFMainScheduleSection(
    ov::Tensor&& main_schedule,
    const std::function<std::string(const std::string&)>& encryption_callback)
    : ISection(SectionTypeCode::ELF_MAIN_SCHEDULE, PAGE_ALIGNED_BEGINNING),
      m_graph_or_schedule(std::make_pair(std::move(main_schedule), std::nullopt)),
      m_encryption_callback(encryption_callback),
      m_logger("ELFMainScheduleSection", Logger::global().level()) {}

std::vector<std::shared_ptr<CREToken>> ELFMainScheduleSection::get_cre_tokens(
    const std::unordered_map<SectionID, std::shared_ptr<ISection>>& all_registered_sections) const {
    for (const auto& [section_id, section] : all_registered_sections) {
        if (section->get_type() == SectionTypeCode::COMPILER_SCHEDULES_PACK_INFO) {
            return {};
        }
    }

    OPENVINO_ASSERT(get_id().has_value());
    m_logger.debug("Returned ELF_MAIN_SCHEDULE_%u for CRE registration", get_id().value().get_value());
    return {std::make_shared<SectionType>(get_type()), std::make_shared<SectionID>(get_id().value())};
}

void ELFMainScheduleSection::encode(const ov::runtime::hsm::SectionSink& sink) const {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "ELFMainScheduleSection::encode");
    const auto* graph = std::get_if<std::shared_ptr<IGraph>>(&m_graph_or_schedule);
    const auto* schedule_and_requirements =
        std::get_if<std::pair<ov::Tensor, std::optional<std::string>>>(&m_graph_or_schedule);
    OPENVINO_ASSERT(graph || schedule_and_requirements, INVALID_STATE_MESSAGE);

    if (!m_encryption_callback) {
        m_logger.debug("Writing the schedule without encrypting it");
        if (graph) {
            (*graph)->export_main_blob(sink);
            return;
        }
        utils::write_blob(schedule_and_requirements->first, sink);
        return;
    }

    m_logger.debug("Encrypting and writing the schedule");
    std::string encrypted_payload;
    {
        std::string tmp_plain_payload;
        {
            std::stringstream tmp_stream;
            const auto tmp_sink = [&tmp_stream](ov::util::MemoryView data) {
                tmp_stream.write(reinterpret_cast<const char*>(data.data()), data.size());
                OPENVINO_ASSERT(tmp_stream, "Stream invalidated during blob writing");
            };

            if (graph) {
                (*graph)->export_main_blob(tmp_sink);  // +1x blob size
            } else {
                utils::write_blob(schedule_and_requirements->first, tmp_sink);  // +1x blob size
            }
            tmp_plain_payload = tmp_stream.str();  // +2x blob size
        }  // -1x blob size when deallocating temporary stringstream
        encrypted_payload = m_encryption_callback(tmp_plain_payload);  // +2x blob size
    }  // -1x blob size when deallocating temporary blob string

    sink({reinterpret_cast<const std::byte*>(encrypted_payload.c_str()), encrypted_payload.size()});
}

void ELFMainScheduleSection::set_graph(const std::shared_ptr<IGraph>& graph) {
    OPENVINO_ASSERT(graph, NULL_GRAPH_MESSAGE);
    m_graph_or_schedule = graph;
}

void ELFMainScheduleSection::set_encryption_callback(
    const std::function<std::string(const std::string&)> encryption_callback) {
    m_encryption_callback = encryption_callback;
}

ov::Tensor ELFMainScheduleSection::get_schedule() const {
    const auto* schedule_and_requirements =
        std::get_if<std::pair<ov::Tensor, std::optional<std::string>>>(&m_graph_or_schedule);
    OPENVINO_ASSERT(schedule_and_requirements, INVALID_STATE_MESSAGE);
    return schedule_and_requirements->first;
}

void ELFMainScheduleSection::decrypt(const std::function<std::string(const std::string&)>& decryption_callback) {
    auto* schedule_and_requirements =
        std::get_if<std::pair<ov::Tensor, std::optional<std::string>>>(&m_graph_or_schedule);
    OPENVINO_ASSERT(schedule_and_requirements, INVALID_STATE_MESSAGE);

    m_logger.debug("Decrypting the schedule");
    utils::decrypt_payload(schedule_and_requirements->first, decryption_callback, m_logger);
}

std::optional<std::shared_ptr<ISection>> ELFMainScheduleSection::decode(const ov::runtime::hsm::Section& section) {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "ELFMainScheduleSection::decode");
    const Logger logger("ELFMainScheduleSection", Logger::global().level());
    // The dynamic schedule section leverages the ELF main schedule one. So, the tag of the section may be either of
    // these two.
    OPENVINO_ASSERT(section.tag().id() == static_cast<uint32_t>(SectionTypeCode::ELF_MAIN_SCHEDULE) ||
                        section.tag().id() == static_cast<uint32_t>(SectionTypeCode::DYNAMIC_SCHEDULE),
                    "Logic error: the decoder received a section of the wrong type");
    if (section.tag().is_inline()) {
        logger.error("Malformed section tag: the received tag has inline type instead of pointer");
        return std::nullopt;
    }

    const size_t main_schedule_size = section.size();
    std::shared_ptr<ELFMainScheduleSection> result;
    logger.debug("Reading the schedule, size: %zu", main_schedule_size);

    if (const ov::util::MemoryView content_view = section.view(); !content_view.empty()) {
        result = std::make_shared<ELFMainScheduleSection>(
            ov::Tensor(ov::element::Type_t::u8, ov::Shape({content_view.size()}), content_view.data()),
            nullptr);
        logger.debug("A view tensor containing the schedule has been created");
    } else {
        ov::Tensor main_schedule = utils::allocate_aligned_tensor(main_schedule_size);
        if (!section.read(main_schedule.data())) {
            return std::nullopt;
        }

        logger.info(NEW_PAGE_ALIGNED_BUFFER_MESSAGE.data(), main_schedule_size);
        result = std::make_shared<ELFMainScheduleSection>(std::move(main_schedule), nullptr);
    }

    return result;
}

std::optional<std::string> ELFMainScheduleSection::get_individual_runtime_requirements() const {
    std::optional<std::string> requirements;
    std::visit(ov::util::VariantVisitor{
                   [&](std::shared_ptr<IGraph> graph) {
                       requirements = graph->get_compatibility_descriptor();
                       requirements = requirements.has_value() ? std::make_optional(compat::LIST_START_DELIMITER +
                                                                                    std::string(requirements.value()) +
                                                                                    compat::LIST_END_DELIMITER)
                                                               : std::nullopt;
                   },
                   [&](std::pair<ov::Tensor, std::optional<std::string>> schedule_and_requirements) {
                       requirements = schedule_and_requirements.second;
                   }},
               m_graph_or_schedule);

    return requirements;
}

void ELFMainScheduleSection::set_tensor_source(const std::shared_ptr<ov::Tensor>& tensor_source) {
    auto* schedule_and_requirements =
        std::get_if<std::pair<ov::Tensor, std::optional<std::string>>>(&m_graph_or_schedule);
    OPENVINO_ASSERT(schedule_and_requirements, INVALID_STATE_MESSAGE);
    schedule_and_requirements->first = ov::Tensor(schedule_and_requirements->first, tensor_source);
}

void ELFMainScheduleSection::set_individual_runtime_requirements(const std::string_view runtime_requirements) {
    auto* schedule_and_requirements =
        std::get_if<std::pair<ov::Tensor, std::optional<std::string>>>(&m_graph_or_schedule);
    OPENVINO_ASSERT(schedule_and_requirements, INVALID_STATE_MESSAGE);
    schedule_and_requirements->second = runtime_requirements;
}

ELFInitSchedulesSection::ELFInitSchedulesSection(
    const std::shared_ptr<IGraph>& weightless_graph,
    const std::function<std::string(const std::string&)>& encryption_callback)
    : ISection(SectionTypeCode::ELF_INIT_SCHEDULES, PAGE_ALIGNED_BEGINNING),
      m_graph_or_schedules(weightless_graph),
      m_encryption_callback(encryption_callback),
      m_logger("ELFInitSchedulesSection", Logger::global().level()) {
    OPENVINO_ASSERT(weightless_graph, NULL_GRAPH_MESSAGE);
    OPENVINO_ASSERT(weightless_graph->get_kind() == GraphKind::Weightless);
}

ELFInitSchedulesSection::ELFInitSchedulesSection(
    std::vector<ov::Tensor>&& init_schedules,
    const std::function<std::string(const std::string&)>& encryption_callback)
    : ISection(SectionTypeCode::ELF_INIT_SCHEDULES, PAGE_ALIGNED_BEGINNING),
      m_graph_or_schedules(std::move(init_schedules)),
      m_encryption_callback(encryption_callback),
      m_logger("ELFInitSchedulesSection", Logger::global().level()) {}

std::vector<std::shared_ptr<CREToken>> ELFInitSchedulesSection::get_cre_tokens(
    const std::unordered_map<SectionID, std::shared_ptr<ISection>>& all_registered_sections) const {
    for (const auto& [section_id, section] : all_registered_sections) {
        if (section->get_type() == SectionTypeCode::COMPILER_SCHEDULES_PACK_INFO) {
            return {};
        }
    }

    OPENVINO_ASSERT(get_id().has_value());
    m_logger.debug("Returned ELF_INIT_SCHEDULES_%u for CRE registration", get_id().value().get_value());
    return {std::make_shared<SectionType>(get_type()), std::make_shared<SectionID>(get_id().value())};
}

void ELFInitSchedulesSection::encode(const ov::runtime::hsm::SectionSink& sink) const {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "ELFInitSchedulesSection::encode");
    const auto* graph = std::get_if<std::shared_ptr<IGraph>>(&m_graph_or_schedules);
    const auto* schedules = std::get_if<std::vector<ov::Tensor>>(&m_graph_or_schedules);
    OPENVINO_ASSERT(graph || schedules, INVALID_STATE_MESSAGE);

    const size_t number_of_inits_before_cast = graph ? (*graph)->get_number_of_inits() : schedules->size();
    OPENVINO_ASSERT(number_of_inits_before_cast <= std::numeric_limits<uint16_t>::max());
    const auto number_of_inits = static_cast<uint16_t>(number_of_inits_before_cast);
    m_logger.debug("Writting %u init schedules", number_of_inits);

    std::vector<uint64_t> init_sizes;
    if (!m_encryption_callback) {
        if (graph) {
            init_sizes = (*graph)->export_init_blobs(sink);
        } else {
            for (const auto& schedule : *schedules) {
                init_sizes.push_back(utils::write_blob(schedule, sink).first);
            }
        }
    } else {
        // Encrypt and write every compiler schedule
        std::string encrypted_payload;
        {
            std::string tmp_plain_payload;
            {
                std::stringstream tmp_stream;
                const auto tmp_sink = [&tmp_stream](ov::util::MemoryView data) {
                    tmp_stream.write(reinterpret_cast<const char*>(data.data()), data.size());
                    OPENVINO_ASSERT(tmp_stream, "Stream invalidated during blob writing");
                };

                if (graph) {
                    init_sizes = (*graph)->export_init_blobs(tmp_sink);
                } else {
                    for (const auto& schedule : *schedules) {
                        init_sizes.push_back(utils::write_blob(schedule, tmp_sink).first);
                    }
                }
                tmp_plain_payload = tmp_stream.str();  // +2x init schedules size
            }  // -1x init schedules size when deallocating temporary stringstream

            uint64_t cursor = 0;
            for (auto& init_size : init_sizes) {
                encrypted_payload = m_encryption_callback(
                    tmp_plain_payload.substr(cursor, init_size));  // +2x single init schedule size
                sink({reinterpret_cast<const std::byte*>(encrypted_payload.c_str()), encrypted_payload.size()});

                cursor += init_size;
                init_size = encrypted_payload.size();  // The final init size should correspond to the encrypted content
            }
        }  // -1x blob size when deallocating temporary blob string
    }

    // Go back and write the sizes of the init schedules
    for (const uint64_t init_size : init_sizes) {
        sink({reinterpret_cast<const std::byte*>(&init_size), sizeof(init_size)});
        m_logger.debug("Init size %" PRIu64 " written", init_size);
    }

    sink({reinterpret_cast<const std::byte*>(&number_of_inits), sizeof(number_of_inits)});
}

void ELFInitSchedulesSection::set_graph(const std::shared_ptr<IGraph>& weightless_graph) {
    OPENVINO_ASSERT(weightless_graph, NULL_GRAPH_MESSAGE);
    OPENVINO_ASSERT(weightless_graph->get_kind() == GraphKind::Weightless);
    m_graph_or_schedules = weightless_graph;
}

void ELFInitSchedulesSection::set_encryption_callback(
    const std::function<std::string(const std::string&)> encryption_callback) {
    m_encryption_callback = encryption_callback;
}

std::vector<ov::Tensor> ELFInitSchedulesSection::get_schedules() const {
    const auto* schedules = std::get_if<std::vector<ov::Tensor>>(&m_graph_or_schedules);
    OPENVINO_ASSERT(schedules, INVALID_STATE_MESSAGE);
    return *schedules;
}

void ELFInitSchedulesSection::decrypt(const std::function<std::string(const std::string&)>& decryption_callback) {
    auto* schedules = std::get_if<std::vector<ov::Tensor>>(&m_graph_or_schedules);
    OPENVINO_ASSERT(schedules, INVALID_STATE_MESSAGE);

    for (ov::Tensor& schedule : *schedules) {
        utils::decrypt_payload(schedule, decryption_callback, m_logger);
    }
}

std::optional<std::shared_ptr<ISection>> ELFInitSchedulesSection::decode(const ov::runtime::hsm::Section& section) {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "ELFInitSchedulesSection::decode");
    Logger logger("ELFInitSchedulesSection", Logger::global().level());

    OPENVINO_ASSERT(section.tag().id() == static_cast<uint32_t>(SectionTypeCode::ELF_INIT_SCHEDULES),
                    "Logic error: the decoder received a section of the wrong type");
    if (section.tag().is_inline()) {
        logger.error("Malformed section tag: the received tag has inline type instead of pointer");
        return std::nullopt;
    }
    if (section.size() < MINIMUM_INIT_SCHEDULES_SECTION_SIZE) {
        logger.error("The given section is too short");
        return std::nullopt;
    }

    // The number of schedules is found at the end
    uint16_t number_of_inits;
    size_t offset = section.size() - sizeof(number_of_inits);
    if (!section.read(offset, sizeof(number_of_inits), &number_of_inits)) {
        return std::nullopt;
    }
    if (number_of_inits > (section.size() - sizeof(number_of_inits)) / SIZE_OF_INIT_SCHEDULE_SIZE) {
        logger.error(
            "The number of init schedules read from the blob is too great relative to the size of the section");
        return std::nullopt;
    }

    logger.debug("Parsed number of init schedules: %" PRIu16, number_of_inits);

    std::vector<ov::Tensor> init_schedules;
    if (number_of_inits == 0) {
        if (section.size() != MINIMUM_INIT_SCHEDULES_SECTION_SIZE) {
            logger.error("Failed to read the whole content of the section");
            return std::nullopt;
        }
        return std::make_shared<ELFInitSchedulesSection>(std::move(init_schedules), nullptr);
    }

    // The sizes of the schedules precede the number of schedules
    offset = section.size() - sizeof(number_of_inits) - number_of_inits * SIZE_OF_INIT_SCHEDULE_SIZE;
    uint16_t remaining_inits = number_of_inits;
    size_t total_init_sizes = 0;
    std::vector<uint64_t> init_sizes;
    uint64_t value;
    while (remaining_inits--) {
        if (!section.read(offset, sizeof(value), &value)) {
            return std::nullopt;
        }
        offset += sizeof(value);
        init_sizes.push_back(value);

        if (total_init_sizes > total_init_sizes + value) {
            logger.error("Integer overflow");
            return std::nullopt;
        }
        total_init_sizes += value;

        logger.debug("Init schedule parsed size: %" PRIu64, value);
    }

    if (total_init_sizes != section.size() - sizeof(number_of_inits) - number_of_inits * SIZE_OF_INIT_SCHEDULE_SIZE) {
        logger.error("The sum of the parsed init schedule sizes does not correspond to the current section size");
        return std::nullopt;
    }

    offset = 0;

    for (const auto& init_size : init_sizes) {
        ov::Tensor init_schedule;

        if (const ov::util::MemoryView content_view = section.view(); !content_view.empty()) {
            init_schedule = ov::Tensor(ov::element::Type_t::u8, ov::Shape({init_size}), content_view.data() + offset);
            offset += init_size;
        } else {
            init_schedule = utils::allocate_aligned_tensor(init_size);
            if (!section.read(offset, init_size, init_schedule.data())) {
                return std::nullopt;
            }
            offset += init_size;

            logger.info(NEW_PAGE_ALIGNED_BUFFER_MESSAGE.data(), init_size);
        }

        init_schedules.push_back(std::move(init_schedule));
    }

    return std::make_shared<ELFInitSchedulesSection>(std::move(init_schedules), nullptr);
}

void ELFInitSchedulesSection::set_tensor_source(const std::shared_ptr<ov::Tensor>& tensor_source) {
    auto* schedules = std::get_if<std::vector<ov::Tensor>>(&m_graph_or_schedules);
    OPENVINO_ASSERT(schedules, INVALID_STATE_MESSAGE);
    for (ov::Tensor& schedule : *schedules) {
        schedule = ov::Tensor(schedule, tensor_source);
    }
}

DynamicScheduleSection::DynamicScheduleSection(
    const std::shared_ptr<IGraph>& graph,
    const std::function<std::string(const std::string&)>& encryption_callback)
    : ISection(SectionTypeCode::DYNAMIC_SCHEDULE, PAGE_ALIGNED_BEGINNING),
      m_impl(graph, encryption_callback),
      m_logger("DynamicScheduleSection", Logger::global().level()) {
    OPENVINO_ASSERT(graph, NULL_GRAPH_MESSAGE);
    OPENVINO_ASSERT(graph->get_kind() == GraphKind::Dynamic);
}

DynamicScheduleSection::DynamicScheduleSection(
    ov::Tensor&& main_schedule,
    const std::function<std::string(const std::string&)>& encryption_callback)
    : ISection(SectionTypeCode::DYNAMIC_SCHEDULE, PAGE_ALIGNED_BEGINNING),
      m_impl(std::move(main_schedule), encryption_callback),
      m_logger("DynamicScheduleSection", Logger::global().level()) {}

std::vector<std::shared_ptr<CREToken>> DynamicScheduleSection::get_cre_tokens(
    const std::unordered_map<SectionID, std::shared_ptr<ISection>>& all_registered_sections) const {
    for (const auto& [section_id, section] : all_registered_sections) {
        if (section->get_type() == SectionTypeCode::COMPILER_SCHEDULES_PACK_INFO) {
            return {};
        }
    }

    OPENVINO_ASSERT(get_id().has_value());
    m_logger.debug("Returned DYNAMIC_SCHEDULE_%u for CRE registration", get_id().value().get_value());
    return {std::make_shared<SectionType>(get_type()), std::make_shared<SectionID>(get_id().value())};
}

void DynamicScheduleSection::encode(const ov::runtime::hsm::SectionSink& sink) const {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "DynamicScheduleSection::encode");
    m_logger.debug("Reusing the main schedule section encoder");
    m_impl.encode(sink);
}

void DynamicScheduleSection::set_graph(const std::shared_ptr<IGraph>& graph) {
    OPENVINO_ASSERT(graph, NULL_GRAPH_MESSAGE);
    OPENVINO_ASSERT(graph->get_kind() == GraphKind::Dynamic);
    m_impl.set_graph(std::static_pointer_cast<IGraph>(graph));
}

void DynamicScheduleSection::set_encryption_callback(
    const std::function<std::string(const std::string&)> encryption_callback) {
    m_impl.set_encryption_callback(encryption_callback);
}

ov::Tensor DynamicScheduleSection::get_schedule() const {
    return m_impl.get_schedule();
}

void DynamicScheduleSection::decrypt(const std::function<std::string(const std::string&)>& decryption_callback) {
    m_impl.decrypt(decryption_callback);
}

std::optional<std::shared_ptr<ISection>> DynamicScheduleSection::decode(const ov::runtime::hsm::Section& section) {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "DynamicScheduleSection::decode");
    const Logger logger("DynamicScheduleSection", Logger::global().level());

    OPENVINO_ASSERT(section.tag().id() == static_cast<uint32_t>(SectionTypeCode::DYNAMIC_SCHEDULE),
                    "Logic error: the decoder received a section of the wrong type");
    if (section.tag().is_inline()) {
        logger.error("Malformed section tag: the received tag has inline type instead of pointer");
        return std::nullopt;
    }

    logger.debug("Reusing the main schedule section decoder");
    const auto main_schedule_section = ELFMainScheduleSection::decode(section);
    if (!main_schedule_section.has_value()) {
        return std::nullopt;
    }

    const auto main_schedule_section_casted =
        std::dynamic_pointer_cast<ELFMainScheduleSection>(main_schedule_section.value());
    OPENVINO_ASSERT(main_schedule_section_casted != nullptr);

    return std::make_shared<DynamicScheduleSection>(main_schedule_section_casted->get_schedule(), nullptr);
}

std::optional<std::string> DynamicScheduleSection::get_individual_runtime_requirements() const {
    return m_impl.get_individual_runtime_requirements();
}

void DynamicScheduleSection::set_tensor_source(const std::shared_ptr<ov::Tensor>& tensor_source) {
    m_impl.set_tensor_source(tensor_source);
}

void DynamicScheduleSection::set_individual_runtime_requirements(const std::string_view runtime_requirements) {
    m_impl.set_individual_runtime_requirements(runtime_requirements);
}

}  // namespace intel_npu
