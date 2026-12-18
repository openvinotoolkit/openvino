// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <optional>

#include "hsm_format/isection.hpp"
#include "intel_npu/common/igraph.hpp"
#include "intel_npu/utils/logger/logger.hpp"

namespace intel_npu {

/**
 * @brief Class handling the writing, parsing and encryption/decryption of a compiler ELF main schedule.
 */
class ELFMainScheduleSection final : public ISection {
public:
    /**
     * @note Intended to be used on the compilation path. The graph object is required to conveniently export the
     * schedule.
     * @note A page alignment value is stored as attribute. This value will be handed over to the HSM writer, and this
     * writer will take care of adding the necessary padding.
     */
    explicit ELFMainScheduleSection(
        const std::shared_ptr<IGraph>& graph,
        const std::function<std::string(const std::string&)>& encryption_callback = nullptr);

    /**
     * @note Intended to be used on the import path. A "graph" object is not immediately available after parsing the
     * section. Building a "graph" requires backend components, that are part of a different module.
     * @note A page alignment value is stored as attribute. This value will be handed over to the HSM writer, and this
     * writer will take care of adding the necessary padding.
     */
    explicit ELFMainScheduleSection(
        ov::Tensor&& main_schedule,
        const std::function<std::string(const std::string&)>& encryption_callback = nullptr);

    /**
     * @details The plugin importer needs to know how to handle ELF schedules to properly work with the content of this
     * section. Each schedule has individual requirements that need to be interpreted by the compiler, thus the need to
     * add the id token as well.
     *
     * If the schedule belongs to one of several schedule variants, the @ref ScheduleVariantsSection writes the
     * requirements of all variants instead.
     * @return The section type and id as CRE tokens, or nothing if the schedule belongs to a schedule variant
     */
    std::vector<std::shared_ptr<CREToken>> get_cre_tokens(
        const std::unordered_map<SectionID, std::shared_ptr<ISection>>& all_registered_sections) const override;

    /**
     * @brief Exports the schedule, either in plain format or encrypted.
     * @details The compiler schedule has both boundaries page aligned. The starting padding region is placed by the
     * OV HSM writer. The tailing one is added by the graph holding the schedule. An imported schedule that has not been
     * handed over to a graph (e.g. a schedule variant the device does not run) already contains its tailing padding,
     * and is written as is.
     * @note The compiler schedule is encrypted before writing only if an encryption callback is available.
     */
    void encode(const ov::runtime::hsm::SectionSink& sink) const override;

    /**
     * @brief Stores the given graph. The previously stored schedule (as tensor) will be discarded.
     * @note This method is intended to be called once the blob ownership responsability is transferred to the "graph"
     * object.
     */
    void set_graph(const std::shared_ptr<IGraph>& graph);

    /**
     * @brief Sets the encryption callback to be used once serialization via @ref encode is requested.
     * @details A `nullptr` callback means no encryption will be performed. Otherwise, encryption will be performed
     * using the provided callback.
     */
    void set_encryption_callback(const std::function<std::string(const std::string&)> encryption_callback);

    /**
     * @throws ov::Exception if in its current state the object holds a "graph", not a tensor.
     */
    ov::Tensor get_schedule() const;

    /**
     * @brief Extracts the schedule from the HSM section, and creates a new @ref ELFMainScheduleSection to hold it.
     * @note No decryption is performed at this stage. Decryption should be requested separately using the @ref decrypt
     * call.
     */
    static std::optional<std::shared_ptr<ISection>> decode(const ov::runtime::hsm::Section& section);

    /**
     * @brief Decrypts the ov::Tensor held by this object.
     * @note A check should be done prior to calling this to verify whether or not the schedule was encrypted in the
     * first place.
     */
    void decrypt(const std::function<std::string(const std::string&)>& decryption_callback);

    /**
     * @brief Keeps the given object alive as long as the schedule held as a tensor, e.g. the tensor the compiled model
     * was imported from, into which the schedule is a view.
     * @throws ov::Exception if in its current state the object holds a "graph", not a tensor.
     */
    void retain_schedule_owner(const std::shared_ptr<void>& owner);

    /**
     * @brief Sets the compiler requirements of a schedule held as a tensor, as found in the imported compiled model.
     * @details Used instead of the requirements of the graph if the schedule is never handed over to a graph.
     */
    void set_individual_runtime_requirements(const std::optional<std::string>& requirements);

    /**
     * @brief Extracts the compiler requirements for the current schedule
     */
    std::optional<std::string> get_individual_runtime_requirements() const override;

private:
    /**
     * @brief Where the compiler schedule is found. Either the graph or the current class handles ownership.
     */
    std::variant<std::shared_ptr<IGraph>, ov::Tensor> m_graph_or_schedule;
    /**
     * @brief The compiler requirements of a schedule held as a tensor, see @ref set_individual_runtime_requirements.
     */
    std::optional<std::string> m_individual_runtime_requirements;
    /**
     * @brief Used to encrypt the schedule before writing it if available.
     * @note Encryption will happen only if this attribute is not null.
     */
    std::function<std::string(const std::string&)> m_encryption_callback;

    Logger m_logger;
};

/**
 * @brief Class handling the writing, parsing and encryption/decryption of compiler ELF init schedules.
 * @note This section should be deployed only when weights separation is involved.
 */
class ELFInitSchedulesSection final : public ISection {
public:
    /**
     * @note Intended to be used on the compilation path. The graph object is required to conveniently export the
     * schedules.
     * @note A page alignment value is stored as attribute. This value will be handed over to the HSM writer, and this
     * writer will take care of adding the necessary padding.
     */
    explicit ELFInitSchedulesSection(
        const std::shared_ptr<IGraph>& weightless_graph,
        const std::function<std::string(const std::string&)>& encryption_callback = nullptr);

    /**
     * @note Intended to be used on the import path. A "graph" object is not immediately available after parsing the
     * section. Building a "graph" requires backend components, that are part of a different module.
     * @note A page alignment value is stored as attribute. This value will be handed over to the HSM writer, and this
     * writer will take care of adding the necessary padding.
     */
    explicit ELFInitSchedulesSection(
        std::vector<ov::Tensor>&& init_schedules,
        const std::function<std::string(const std::string&)>& encryption_callback = nullptr);

    /**
     * @details The plugin importer needs to know how to handle ELF init schedules to properly work with the content of
     * this section. Unlike the main schedule, init schedules do not have individual requirements that need to go
     * through the compiler for validation. The ID was appended to assure the section is mandatory. The import should
     * fail if the init schedule(s) cannot be parsed.
     * @return The section type and ID as a CRE tokens
     */
    std::vector<std::shared_ptr<CREToken>> get_cre_tokens(
        const std::unordered_map<SectionID, std::shared_ptr<ISection>>& all_registered_sections) const override;

    /**
     * @brief Exports the schedules, either in plain format or encrypted. The following format is used:
     * <padding><schedule 1 content><padding> ... <schedule n content><padding>
     * <schedule 1 size> ... <schedule n size> <number of schedules>
     * @details Each padding region ensures the i-th compiler schedule has both boundaries page aligned. The starting
     * padding region is placed by the OV HSM writer. Imported schedules that have not been handed over to a graph
     * (e.g. a schedule variant the device does not run) already contain their padding, and are written as they are.
     * @note The compiler schedules are encrypted before writing only if an encryption callback is available.
     */
    void encode(const ov::runtime::hsm::SectionSink& sink) const override;

    /**
     * @brief Stores the given graph. The previously stored schedules (as tensors) will be discarded.
     * @note This method is intended to be called once the blob ownership responsability is transferred to the "graph"
     * object.
     */
    void set_graph(const std::shared_ptr<IGraph>& weightless_graph);

    /**
     * @brief Sets the encryption callback to be used once serialization via @ref encode is requested.
     * @details A `nullptr` callback means no encryption will be performed. Otherwise, all schedules will be encrypted
     * using the provided callback.
     */
    void set_encryption_callback(const std::function<std::string(const std::string&)> encryption_callback);

    /**
     * @throws ov::Exception if in its current state the object holds "graphs", not tensors.
     */
    std::vector<ov::Tensor> get_schedules() const;

    /**
     * @brief Extracts the schedules from the HSM section, and creates a new @ref ELFInitSchedulesSection to hold them.
     * The following format is expected:
     * <padding><schedule 1 content><padding> ... <schedule n content><padding>
     * <schedule 1 size> ... <schedule n size> <number of schedules>
     * @details Each padding region ensures the i-th compiler schedule has both boundaries page aligned. The starting
     * padding region is skipped by the OV HSM writer.
     * @note No decryption is performed at this stage. Decryption should be requested separately using the @ref decrypt
     * call.
     */
    static std::optional<std::shared_ptr<ISection>> decode(const ov::runtime::hsm::Section& section);

    /**
     * @brief Decrypts the tensors held by this object.
     * @note A check should be done prior to calling this to verify whether or not the schedules were encrypted in the
     * first place.
     */
    void decrypt(const std::function<std::string(const std::string&)>& decryption_callback);

    /**
     * @brief Keeps the given object alive as long as the schedules held as tensors, e.g. the tensor the compiled model
     * was imported from, into which the schedules are views.
     * @throws ov::Exception if in its current state the object holds a "graph", not tensors.
     */
    void retain_schedules_owner(const std::shared_ptr<void>& owner);

private:
    /**
     * @brief Where the compiler schedules are found. Either the graph or the current class handles ownership.
     */
    std::variant<std::shared_ptr<IGraph>, std::vector<ov::Tensor>> m_graph_or_schedules;
    /**
     * @brief Used to encrypt the schedules before writing it if available.
     * @note Encryption will happen only if this attribute is not null.
     */
    std::function<std::string(const std::string&)> m_encryption_callback;

    Logger m_logger;
};

/**
 * @brief Class handling the writing, parsing and encryption/decryption of a compiler dynamic schedule.
 */
class DynamicScheduleSection final : public ISection {
public:
    /**
     * @note Intended to be used on the compilation path. The graph object is required to conveniently export the
     * schedule.
     * @note A page alignment value is stored as attribute. This value will be handed over to the HSM writer, and this
     * writer will take care of adding the necessary padding.
     */
    explicit DynamicScheduleSection(
        const std::shared_ptr<IGraph>& graph,
        const std::function<std::string(const std::string&)>& encryption_callback = nullptr);

    /**
     * @note Intended to be used on the import path. A "graph" object is not immediately available after parsing the
     * section. Building a "graph" requires backend components, that are part of a different module.
     * @note A page alignment value is stored as attribute. This value will be handed over to the HSM writer, and this
     * writer will take care of adding the necessary padding.
     */
    explicit DynamicScheduleSection(
        ov::Tensor&& main_schedule,
        const std::function<std::string(const std::string&)>& encryption_callback = nullptr);

    /**
     * @details The plugin importer needs to know how to handle dynamic schedules to properly work with the content of
     * this section. Each schedule has individual requirements that need to be interpreted by the compiler, thus the
     * need to add the id token as well.
     * @return The section type and id as CRE tokens
     */
    std::vector<std::shared_ptr<CREToken>> get_cre_tokens(
        const std::unordered_map<SectionID, std::shared_ptr<ISection>>& all_registered_sections) const override;

    /**
     * @brief Exports the schedule being held by the graph, either in plain format or encrypted.
     * @details The compiler schedule has both boundaries page aligned. The starting padding region is placed by the
     * OV HSM writer. The tailing one is added in this method.
     * @note The compiler schedule is encrypted before writing only if an encryption callback is available.
     */
    void encode(const ov::runtime::hsm::SectionSink& sink) const override;

    /**
     * @brief Stores the given graph. The previously stored schedule (as tensor) will be discarded.
     * @note This method is intended to be called once the blob ownership responsability is transferred to the "graph"
     * object.
     */
    void set_graph(const std::shared_ptr<IGraph>& graph);

    /**
     * @brief Sets the encryption callback to be used once serialization via @ref encode is requested.
     * @details A `nullptr` callback means no encryption will be performed. Otherwise, encryption will be performed
     * using the provided callback.
     */
    void set_encryption_callback(const std::function<std::string(const std::string&)> encryption_callback);

    /**
     * @throws ov::Exception if in its current state the object holds a "graph", not a tensor.
     */
    ov::Tensor get_schedule() const;

    /**
     * @brief Extracts the schedule from the HSM section, and creates a new @ref DynamicScheduleSection to hold it.
     * @note No decryption is performed at this stage. Decryption should be requested separately using the @ref decrypt
     * call.
     */
    static std::optional<std::shared_ptr<ISection>> decode(const ov::runtime::hsm::Section& section);

    /**
     * @brief Decrypts the ov::Tensor held by this object.
     * @note A check should be done prior to calling this to verify whether or not the schedule was encrypted in the
     * first place.
     */
    void decrypt(const std::function<std::string(const std::string&)>& decryption_callback);

    /**
     * @brief Extracts the compiler requirements for the current schedule
     */
    std::optional<std::string> get_individual_runtime_requirements() const override;

private:
    /**
     * @note The dynamic schedule is handled almost the same as the ELFMainSchedule. Thus this attribute.
     */
    ELFMainScheduleSection m_impl;

    Logger m_logger;
};

}  // namespace intel_npu
