// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <string>

#include "blob_source.hpp"
#include "compiler_option_support_helper.hpp"
#include "hsm_format/hsm_sections_registry.hpp"
#include "intel_npu/common/igraph.hpp"
#include "intel_npu/common/npu.hpp"
#include "intel_npu/config/config.hpp"
#include "intel_npu/utils/vcl/vcl_function_table_provider.hpp"
#include "metadata.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov {

class ICore;

}

namespace intel_npu {

/**
 * @brief Prepare a lowered clone for weightless GGUF compilation or import.
 * @return The lowered clone if it contains GGUF file weights, otherwise nullptr.
 */
std::shared_ptr<ov::Model> prepare_weightless_gguf(const std::shared_ptr<const ov::Model>& model);

/**
 * @brief Abstract class used as the base for importing blobs of different formats.
 */
class IBlobFormatImporter {
public:
    /**
     * @param original_model The model used for compiling the target blob. This parameter may be used as a source of
     * weights only if the blob was compiled using the weights separation feature. Can be "nullptr", in which case the
     * "weights path" from the configuration object may be used as the source of weights instead.
     * @param backend The current backend in use, required for creating and using a parser.
     * @param config Used for multiple purposes such as: extracting the log level, weights path, decryption callbacks.
     * @param logger A logger that should already use the name of the subclass.
     */
    IBlobFormatImporter(const std::shared_ptr<const ov::Model>& original_model,
                        const ov::SoPtr<IEngineBackend>& backend,
                        const Config& config,
                        const Logger& logger);

    /**
     * @brief Parses the current blob to create a graph type of object.
     * @details This function calls multiple virtual methods in order to extract from the current format all information
     * it needs (e.g. the compiler main schedule) to build the graph object.
     *
     * @param network_name The resulted graph object will use this network name.
     * @param core The OV core. The weights separation feature may depend on this object to extract the original
     * weights.
     * @param vclFunctionsProvider Supplies the VCL entry points provider, forwarded to the parser factory.
     * @return A graph object. The type of graph depends on the content of the blob. E.g. a "weightless" graph will be
     * returned if the weights separation feature was detected.
     */
    std::shared_ptr<IGraph> create_graph(const std::string_view network_name,
                                         const std::shared_ptr<ov::ICore>& core,
                                         const VCLFunctionTableProvider& vclFunctionsProvider);

    /**
     * @brief Uses the metadata of the resulted graph object to build a minimalistic OV model.
     * @note This should be called only after "create_graph".
     * @throws ov::AssertFailure if called before "create_graph" (invalid state).
     *
     * @return A model object containing only "Parameter" and "Result" nodes, according to the metadata stored in the
     * graph object.
     */
    std::shared_ptr<ov::Model> create_dummy_model() const;

    /**
     * @brief Creates a new @ref HSMSectionsRegistry using the data parsed from the blob. The @ref HSMSectionsRegistry
     * can later be used to re-export the blob.
     */
    virtual HSMSectionsRegistry get_hsm_sections_registry() = 0;

    Config get_config() const;

    virtual ~IBlobFormatImporter() = default;

protected:
    std::shared_ptr<IGraph> m_graph;
    std::optional<int64_t> m_batch_size;
    ov::SoPtr<IEngineBackend> m_backend;

    Config m_config;
    Logger m_logger;

private:
    /**
     * @brief Decrypts all schedules (main and inits if applicable) if all conditions are met (e.g. a decryption
     * callback was provided).
     */
    virtual void decrypt_schedules() = 0;

    /**
     * @brief Extracts the compiler main schedule as a tensor.
     */
    virtual ov::Tensor extract_main_schedule() const = 0;

    /**
     * @brief If weights separation was used, the init schedules will be extracted as tensors.
     */
    virtual std::optional<std::vector<ov::Tensor>> extract_init_schedules() const = 0;

    /**
     * @brief If a batch size was stored, this method will be used to extract it.
     */
    virtual std::optional<int64_t> extract_batch_size() const = 0;

    /**
     * @brief If input/output layouts were stored, this method will be used to extract them.
     * @note The layouts are only used as optional information within the "dummy" model.
     */
    virtual std::optional<std::pair<std::vector<ov::Layout>, std::vector<ov::Layout>>> extract_layouts() const = 0;

    /**
     * @brief If a compiler version was stored, this method will be used to extract it.
     */
    virtual std::optional<uint32_t> extract_compiler_version() const = 0;

    /**
     * @brief If a compiler compatibility string was stored, this method will be used to extract it.
     */
    virtual std::optional<std::string> extract_compiler_compatibility_descriptor() const = 0;

    virtual std::optional<BlobType> extract_blob_type() const = 0;

    /**
     * @brief Registers the compiler version inside the configuration attribute if a version is found within the
     * blob.
     */
    void register_compiler_version();

    /**
     * @brief A potential source of weights for weights separation. Can be `nullptr`.
     */
    std::shared_ptr<const ov::Model> m_original_model;
};

namespace blob_format_importer_factory {

/**
 * @brief Identifies the blob format used for the given blob and creates the corresponding importer for it.
 *
 * @param blob_source The target blob.
 * @param is_raw_blob Flag indicating whether or not the whole blob is just a compiler main schedule.
 * @param original_model A potential source of weights for the weights separation feature if necessary. Can be
 * `nullptr`.
 * @param backend Required for various reasons
 * @param option_helper Required for validating the compiler runtime requirements.
 * @param config Will be held by the newly created importer and used for multiple purposes, such as: extracting the log
 * level, weights path, decryption callbacks.
 * @return An importer object of the type that corresponds to the format of the blob.
 */
std::unique_ptr<IBlobFormatImporter> create(BlobSource& blob_source,
                                            const bool is_raw_blob,
                                            const std::shared_ptr<const ov::Model>& original_model,
                                            const ov::SoPtr<IEngineBackend>& backend,
                                            const std::shared_ptr<CompilerOptionSupportHelper>& option_helper,
                                            const Config& config);

}  // namespace blob_format_importer_factory

namespace blob_format_importer_utils {

/**
 * @brief Checks that the I/O descriptors of the main schedule don't describe init schedule weights.
 * @details The init schedule weights descriptors belong to the init schedules only. Their flags are derived from the
 * argument names found in the blob, so an argument of the main schedule using such a name must be rejected. Otherwise,
 * it would be dropped from the imported model and treated as an init schedule buffer by the inference request.
 *
 * @param metadata The I/O descriptors of the main schedule.
 * @throws ov::Exception if at least one descriptor is marked as an init schedule weights descriptor.
 */
void validate_main_schedule_descriptors(const NetworkMetadata& metadata);

/**
 * @brief Checks that the batch size declared by the blob metadata is consistent with the compiled schedule.
 * @details A batch size, either static (greater than 0) or dynamic ("utils::DYNAMIC_BATCH_SIZE"), means that the
 * batching is handled by the plugin: the model has been compiled with a batch of 1 and the plugin runs the schedule
 * once per batch slice. Therefore, every I/O descriptor is expected to have a static batch dimension equal to 1 in the
 * compiled schedule (so no dynamic rank, scalar or dynamic batch dimension is accepted), and no state or shape tensor
 * descriptor is expected, as these cannot be combined with the plugin batching. Dynamic dimensions other than the batch
 * are accepted. The main schedule weights are not checked.
 *
 * @param metadata The I/O descriptors of the main schedule.
 * @param batch_size The batch size declared by the blob metadata, if any. No value means that the batching is not
 * handled by the plugin and nothing is checked. "utils::DYNAMIC_BATCH_SIZE" marks a dynamic batch, which is checked
 * as a static one.
 * @throws ov::Exception if the batch size is 0 or lower than "utils::DYNAMIC_BATCH_SIZE", or if a descriptor
 * doesn't have a static compiled batch dimension equal to 1.
 */
void validate_batch_size(const NetworkMetadata& metadata, const std::optional<int64_t>& batch_size);

}  // namespace blob_format_importer_utils

}  // namespace intel_npu
