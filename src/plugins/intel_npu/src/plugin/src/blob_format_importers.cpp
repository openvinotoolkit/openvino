// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "blob_format_importers.hpp"

#include <algorithm>
#include <string>

#include "intel_npu/common/itt.hpp"
#include "intel_npu/common/parser_factory.hpp"
#include "intel_npu/config/options.hpp"
#include "intel_npu/utils/utils.hpp"
#include "metadata.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/allocator.hpp"

namespace {

using namespace intel_npu;

ov::Tensor allocate_aligned_tensor(size_t blobSize) {
    ov::Allocator customAllocator{utils::AlignedAllocator{utils::STANDARD_PAGE_SIZE}};
    if (blobSize > static_cast<decltype(blobSize)>(std::numeric_limits<std::streamsize>::max())) {
        OPENVINO_THROW("Blob size is too large to be represented on a std::streamsize!");
    }

    return ov::Tensor(ov::element::u8, ov::Shape{blobSize}, customAllocator);
}

// Reads the tile count ('t=<n>') out of a compiler compatibility descriptor, 0 when absent.
size_t get_tile_count(const std::string& descriptor) {
    size_t pos = 0;
    while (pos < descriptor.size()) {
        const size_t end = std::min(descriptor.find(';', pos), descriptor.size());
        if (descriptor.compare(pos, 2, "t=") == 0) {
            try {
                return std::stoul(descriptor.substr(pos + 2, end - pos - 2));
            } catch (const std::exception&) {
                return 0;
            }
        }
        pos = end + 1;
    }
    return 0;
}

/**
 * @brief Picks the entry among those the device could not validate (e.g. a driver without descriptor validation),
 * by tile count alone: the one using the most tiles the device has, else the one using the fewest - the likeliest to
 * run anywhere. Assumes a schedule for N tiles runs on a device with at least N tiles.
 */
size_t select_unvalidated_container_entry(const std::vector<ContainerEntry>& entries,
                                          const std::vector<size_t>& unvalidated,
                                          const std::shared_ptr<IDevice>& device,
                                          const Logger& logger) {
    std::optional<uint32_t> device_tiles;
    try {
        device_tiles = device->getMaxNumSlices();
    } catch (const std::exception& ex) {
        logger.warning("Could not read the tile count of the device: %s", ex.what());
    }

    std::optional<size_t> best_fitting, fewest_tiles;
    for (const size_t i : unvalidated) {
        const size_t tiles = get_tile_count(entries[i].compatibilityDescriptor);
        if (tiles == 0) {
            continue;
        }
        if (device_tiles.has_value() && *device_tiles > 0 && tiles <= *device_tiles &&
            (!best_fitting.has_value() || tiles > get_tile_count(entries[*best_fitting].compatibilityDescriptor))) {
            best_fitting = i;
        }
        if (!fewest_tiles.has_value() || tiles < get_tile_count(entries[*fewest_tiles].compatibilityDescriptor)) {
            fewest_tiles = i;
        }
    }

    const auto [selected, reason] =
        best_fitting.has_value()
            ? std::pair{*best_fitting, "the one using the most tiles the device has"}
            : fewest_tiles.has_value()
                  ? std::pair{*fewest_tiles, "the one using the fewest tiles, as none is known to fit the device"}
                  : std::pair{unvalidated.front(), "the first one, as no entry names its tile count"};
    logger.warning("The device could not validate the blob container entries, importing entry %zu/%zu, %s: '%s'",
                   selected + 1,
                   entries.size(),
                   reason,
                   entries[selected].compatibilityDescriptor.c_str());
    return selected;
}

/**
 * @brief Picks the container entry to import: among the entries the device accepts, the one using the most tiles.
 * Entries without a compatibility descriptor are used only if the device accepts none of the others, and entries the
 * device could not validate only if it accepts none at all - see select_unvalidated_container_entry.
 * @return The index of the entry. Always 0 if there is no device to check against.
 */
size_t select_container_entry(const std::vector<ContainerEntry>& entries,
                              const std::shared_ptr<IDevice>& device,
                              const Logger& logger) {
    if (device == nullptr) {
        return 0;
    }

    std::vector<size_t> unvalidated;
    std::optional<size_t> best;
    size_t best_tiles = 0;
    std::optional<size_t> without_descriptor;
    for (size_t i = 0; i < entries.size(); ++i) {
        const std::string& descriptor = entries[i].compatibilityDescriptor;
        if (descriptor.empty()) {
            logger.debug("Blob container entry %zu/%zu has no compatibility descriptor", i + 1, entries.size());
            if (!without_descriptor.has_value()) {
                without_descriptor = i;
            }
            continue;
        }

        bool accepted = false;
        try {
            accepted = device->validateCompatibilityDescriptor(descriptor);
        } catch (const std::exception& ex) {
            unvalidated.push_back(i);
            logger.warning("Could not validate the blob container entry '%s' against the device: %s",
                           descriptor.c_str(),
                           ex.what());
            continue;
        }
        logger.debug("Blob container entry %zu/%zu %s run on the device: '%s'",
                     i + 1,
                     entries.size(),
                     accepted ? "can" : "cannot",
                     descriptor.c_str());
        if (!accepted) {
            continue;
        }

        const size_t tiles = get_tile_count(descriptor);
        if (!best.has_value() || tiles > best_tiles) {
            best = i;
            best_tiles = tiles;
        }
    }

    if (best.has_value()) {
        logger.info("Importing blob container entry %zu/%zu, the one that can run on the device and uses the most "
                    "tiles: '%s'",
                    *best + 1,
                    entries.size(),
                    entries[*best].compatibilityDescriptor.c_str());
        return *best;
    }
    if (without_descriptor.has_value()) {
        logger.info("Importing blob container entry %zu/%zu, the first one without a compatibility descriptor, since "
                    "the device accepted no entry with one",
                    *without_descriptor + 1,
                    entries.size());
        return *without_descriptor;
    }

    if (!unvalidated.empty()) {
        return select_unvalidated_container_entry(entries, unvalidated, device, logger);
    }

    std::string tried;
    for (const ContainerEntry& entry : entries) {
        tried += (tried.empty() ? "'" : ", '") + entry.compatibilityDescriptor + "'";
    }
    OPENVINO_THROW("None of the ",
                   entries.size(),
                   " entries of the blob container can run on device '",
                   device->getName(),
                   "'. Entries tried: ",
                   tried);
}

constexpr std::string_view HANDLER_FACTORY_LOGGER_NAME = "blob_format_importer_factory";
constexpr std::string_view RAW_BLOB_HANDLER_LOGGER_NAME = "RawBlobImporter";
constexpr std::string_view BLOB_V1_HANDLER_LOGGER_NAME = "BlobFormatV1Importer";

constexpr std::string_view BLOB_COMPATIBILITY_SKIPPED_MESSAGE = "Blob compatibility check skipped.";
constexpr std::string_view MISSING_METADATA_MESSAGE = "The blob is missing the NPU metadata!";
constexpr std::string_view EMPTY_BLOB_MESSAGE = "The blob provided for import is empty";
constexpr std::string_view BLOB_SIZE_SMALLER_THAN_MAGIC =
    "Received a blob for import that is not a raw one and its size is smaller than the size of the magic bytes";
constexpr std::string_view EMPTY_COMPILER_PAYLOAD_MESSAGE =
    "The blob provided for import doesn't have any compiler payload";
constexpr std::string_view DECRYPTING_PAYLOAD_MESSAGE = "Decrypting the compiler payload";
constexpr std::string_view NEW_PAGE_ALIGNED_BUFFER_MESSAGE =
    "The compiler payload has been copied into a new, page aligned buffer";

const std::vector<size_t> CONSTANT_NODE_DUMMY_SHAPE{1};

/**
 * @brief Uses the provided decryption callback to decrypt the given payload.
 */
void decrypt_payload(ov::Tensor& payload, const ov::EncryptionCallbacks& encryption_callbacks, const Logger& logger) {
    std::string decryptedBlobStr;
    {
        std::string encryptedBlobStr(payload.data<const char>(), payload.get_byte_size());  // +1x blob size
        decryptedBlobStr = encryption_callbacks.decrypt(encryptedBlobStr);                  // +1x blob size
    }  // -1x blob size when deallocating temporary encrypted blob string
    ov::Allocator customAllocator{utils::AlignedAllocator{utils::STANDARD_PAGE_SIZE}};
    size_t alignedSize = utils::align_size_to_standard_page_size(decryptedBlobStr.size());
    size_t paddingSize = alignedSize - decryptedBlobStr.size();
    payload = ov::Tensor(ov::element::u8, ov::Shape{alignedSize},
                         customAllocator);  // +1x blob size
    std::memcpy(payload.data<char>(), decryptedBlobStr.c_str(), decryptedBlobStr.size());
    if (paddingSize > 0) {
        // The blob obtained after decryption is expected to be the same as the blob we had before encryption.
        // That means blobs compiled with the current plugin version are expected to be already aligned.
        // However, the alignment might not be mandatory in a future plugin version. For this scenario, the
        // padding is added here in order to make use of this "non-copy optimization".
        logger.warning("Decrypted blob size was not page aligned, additional %zu bytes padding will be added",
                       paddingSize);
        std::memset(payload.data<char>() + decryptedBlobStr.size(), 0, paddingSize);
    }
}  // -1x blob size when deallocating decrypted blob string

/**
 * @brief Creates an "ov::Model" object which contains only the given "parameter" and "result" nodes.
 * @details Using an "ov::Model" object to create the "CompiledModel" is the preferred way of using the OV API.
 * This path allows making use of the already written functions/attributes for handling the I/O information.
 *
 * Note that a stored compiled model does not hold the original IR model within it. The only related information
 * which may be extracted is the original model's "parameter"/"result" nodes. Thus, we need to build a dummy model
 * starting from these fields in order to satisfy the API.
 *
 * @param inputDescriptors Describes the input nodes.
 * @param outputDescriptors Describes the output nodes.
 * @returns The dummy "ov::Model" composed of "parameter" and "result" nodes built using the given descriptors.
 */
std::shared_ptr<ov::Model> create_dummy_model(const std::vector<IODescriptor>& inputDescriptors,
                                              const std::vector<IODescriptor>& outputDescriptors,
                                              const std::optional<int64_t> batchSize,
                                              const std::optional<std::vector<ov::Layout>>& inputLayouts,
                                              const std::optional<std::vector<ov::Layout>>& outputLayouts) {
    ov::ParameterVector parameters;
    ov::ResultVector results;

    for (size_t inputIndex = 0; inputIndex < inputDescriptors.size(); ++inputIndex) {
        const IODescriptor& inputDescriptor = inputDescriptors.at(inputIndex);
        if (inputDescriptor.isStateInput || inputDescriptor.isStateOutput || inputDescriptor.isShapeTensor ||
            inputDescriptor.isInitInputWeights || inputDescriptor.isMainInputWeights) {
            continue;
        }

        auto shape = inputDescriptor.shapeFromIRModel.has_value() ? *inputDescriptor.shapeFromIRModel
                                                                  : inputDescriptor.shapeFromCompiler;

        if (batchSize.has_value()) {
            shape[utils::BATCH_AXIS] = ov::Dimension(batchSize.value());
        }

        std::shared_ptr<ov::op::v0::Parameter> parameter =
            std::make_shared<ov::op::v0::Parameter>(inputDescriptor.precision, shape);

        parameter->set_friendly_name(inputDescriptor.nodeFriendlyName);
        parameter->output(0).get_tensor().set_names(inputDescriptor.outputTensorNames);
        if (inputLayouts.has_value()) {
            parameter->set_layout(inputLayouts->at(inputIndex));
        }
        parameters.push_back(std::move(parameter));
    }

    // The "result" nodes require a parent node in order to satisfy the API conventions. Additionally, a dummy shape for
    // the "Constant" node was required since the specific constructor does not accept "ov::PartialShape" values (a
    // constant can't have dynamic shape). The dummy tensor was also brought in order to register the correct,
    // potentially dynamic, output shape.
    for (size_t outputIndex = 0; outputIndex < outputDescriptors.size(); ++outputIndex) {
        const IODescriptor& outputDescriptor = outputDescriptors.at(outputIndex);
        if (outputDescriptor.isStateInput || outputDescriptor.isStateOutput || outputDescriptor.isShapeTensor ||
            outputDescriptor.isInitOutputWeights) {
            continue;
        }

        std::shared_ptr<ov::Node> constantDummy =
            std::make_shared<ov::op::v0::Constant>(outputDescriptor.precision, CONSTANT_NODE_DUMMY_SHAPE);

        auto shape = outputDescriptor.shapeFromIRModel.has_value() ? *outputDescriptor.shapeFromIRModel
                                                                   : outputDescriptor.shapeFromCompiler;

        if (batchSize.has_value()) {
            shape[utils::BATCH_AXIS] = ov::Dimension(batchSize.value());
        }

        const std::shared_ptr<ov::descriptor::Tensor>& tensorDummy =
            std::make_shared<ov::descriptor::Tensor>(outputDescriptor.precision,
                                                     shape,
                                                     outputDescriptor.outputTensorNames);

        auto& result = results.emplace_back(std::make_shared<ov::op::v0::Result>(constantDummy));
        result->output(0).set_tensor_ptr(tensorDummy);
        if (outputLayouts.has_value()) {
            result->set_layout(outputLayouts->at(outputIndex));
        }
        result->set_friendly_name(outputDescriptor.nodeFriendlyName);
    }

    return std::make_shared<ov::Model>(results, parameters);
}

/**
 * @brief Class used to import a blob that contains only the compiler main schedule.
 */
class RawBlobImporter : public IBlobFormatImporter {
public:
    explicit RawBlobImporter(BlobSource& compiler_main_schedule,
                             const std::shared_ptr<const ov::Model>& original_model,
                             const Config& config)
        : IBlobFormatImporter(original_model,
                              config,
                              Logger(RAW_BLOB_HANDLER_LOGGER_NAME.data(), config.get<LOG_LEVEL>())) {
        const size_t blob_size = compiler_main_schedule.get_remaining_size();
        OPENVINO_ASSERT(blob_size > 0, EMPTY_BLOB_MESSAGE);

        if (!compiler_main_schedule.is_contiguous()) {
            m_main_schedule = allocate_aligned_tensor(blob_size);
            compiler_main_schedule.read_into_buffer(m_main_schedule.data(), blob_size);

            m_logger.info(NEW_PAGE_ALIGNED_BUFFER_MESSAGE.data());
            return;
        }

        m_main_schedule = compiler_main_schedule.create_roi_tensor(blob_size);
    }

private:
    /**
     * @brief Decrypts the compiler main schedule if a decryption callback was received.
     */
    void decrypt_schedules() override {
        const bool is_null_decryption = !(m_config.has(CACHE_ENCRYPTION_CALLBACKS::key().data()) &&
                                          m_config.get<CACHE_ENCRYPTION_CALLBACKS>().decrypt != nullptr);
        if (is_null_decryption) {
            m_logger.debug("No decryption callback found");
            return;
        }

        m_logger.warning(
            "Received decryption callback, but metadata parsing is skipped and cannot determine if blob was "
            "encrypted or not.");

        m_logger.debug(DECRYPTING_PAYLOAD_MESSAGE.data());
        decrypt_payload(m_main_schedule, m_config.get<CACHE_ENCRYPTION_CALLBACKS>(), m_logger);
    }

    ov::Tensor extract_main_schedule() const override {
        return m_main_schedule;
    }

    /**
     * @note N/A
     * @return Always std::nullopt
     */
    std::optional<std::vector<ov::Tensor>> extract_init_schedules() const override {
        return std::nullopt;
    }

    /**
     * @note N/A
     * @return Always std::nullopt
     */
    std::optional<int64_t> extract_batch_size() const override {
        return std::nullopt;
    }

    /**
     * @note N/A
     * @return Always std::nullopt
     */
    std::optional<std::pair<std::vector<ov::Layout>, std::vector<ov::Layout>>> extract_layouts() const override {
        return std::nullopt;
    }

    /**
     * @note N/A
     * @return Always std::nullopt
     */
    std::optional<std::string> extract_compiler_compatibility_descriptor() const override {
        return std::nullopt;
    }

    std::optional<BlobType> extract_blob_type() const override {
        return std::nullopt;
    }

    /**
     * @brief The compiler main schedule, that is also the whole blob received to be imported.
     */
    ov::Tensor m_main_schedule;
};

/**
 * @brief Class used to import a blob that follows the "V1" format: compiler payload + some (non-TLV) metadata
 */
class BlobFormatV1Importer : public IBlobFormatImporter {
public:
    explicit BlobFormatV1Importer(BlobSource& npu_formatted_blob,
                                  const std::shared_ptr<const ov::Model>& original_model,
                                  const Config& config)
        : IBlobFormatImporter(original_model,
                              config,
                              Logger(BLOB_V1_HANDLER_LOGGER_NAME.data(), config.get<LOG_LEVEL>())) {
        // Read only the metadata from the source and check if the blob is compatible. Load the blob into memory only if
        // it passes the compatibility checks.
        m_metadata = read_metadata_from(npu_formatted_blob);

        const size_t compiler_payload_size = m_metadata->get_compiler_payload_size();
        OPENVINO_ASSERT(compiler_payload_size > 0, EMPTY_COMPILER_PAYLOAD_MESSAGE);

        if (!npu_formatted_blob.is_contiguous()) {
            m_compiler_payload = allocate_aligned_tensor(compiler_payload_size);
            npu_formatted_blob.read_into_buffer(m_compiler_payload.data(), compiler_payload_size);

            m_logger.info(NEW_PAGE_ALIGNED_BUFFER_MESSAGE.data());
        } else {
            // ROI tensor to skip the NPU plugin metadata
            m_compiler_payload = npu_formatted_blob.create_roi_tensor(compiler_payload_size);
        }

        register_compiler_version();
    }

private:
    /**
     * @brief Decrypts the whole compiler payload (main schedule + init schedules if applicable) if:
     *   1. A decryption callback was provided and
     *   2. The metadata indicates the blob was encrypted.
     * @throws ov::AssertFailure if the blob was encrypted but no decryption callback was provided.
     */
    void decrypt_schedules() override {
        const bool is_payload_encrypted = m_metadata->is_encrypted_blob().value_or(false);
        const bool is_null_decryption = !(m_config.has(CACHE_ENCRYPTION_CALLBACKS::key().data()) &&
                                          m_config.get<CACHE_ENCRYPTION_CALLBACKS>().decrypt != nullptr);
        if (!is_payload_encrypted) {
            m_logger.debug("The compiler payload is NOT encrypted");
            return;
        }
        OPENVINO_ASSERT(!is_null_decryption, "Blob is encrypted, but no decryption callback was provided!");

        m_logger.debug(DECRYPTING_PAYLOAD_MESSAGE.data());
        decrypt_payload(m_compiler_payload, m_config.get<CACHE_ENCRYPTION_CALLBACKS>(), m_logger);
    }

    ov::Tensor extract_main_schedule() const override {
        const uint64_t main_size = m_metadata->get_main_schedule_size();

        return ov::Tensor(m_compiler_payload, ov::Coordinate{0}, ov::Coordinate{main_size});
    }

    std::optional<std::vector<ov::Tensor>> extract_init_schedules() const override {
        const std::optional<std::vector<uint64_t>> init_sizes = m_metadata->get_init_sizes();
        if (!init_sizes.has_value()) {
            return std::nullopt;
        }

        std::vector<ov::Tensor> init_schedules;
        size_t cursor_position = m_metadata->get_main_schedule_size();

        m_logger.debug("Extracting %zu init schedules", init_sizes->size());

        for (const uint64_t init_size : init_sizes.value()) {
            m_logger.debug("Init size: %llu", init_size);

            init_schedules.push_back(ov::Tensor(m_compiler_payload,
                                                ov::Coordinate{cursor_position},
                                                ov::Coordinate{cursor_position + init_size}));
            cursor_position += init_size;
        }

        return init_schedules;
    }

    std::optional<int64_t> extract_batch_size() const override {
        const std::optional<int64_t> batch_size = m_metadata->get_batch_size();
        if (batch_size.has_value()) {
            m_logger.debug("Extracted batch size: %lld", static_cast<long long>(batch_size.value()));
        }
        return batch_size;
    }

    std::optional<std::pair<std::vector<ov::Layout>, std::vector<ov::Layout>>> extract_layouts() const override {
        std::optional<std::vector<ov::Layout>> input_layouts = m_metadata->get_input_layouts();
        if (!input_layouts.has_value()) {
            return std::nullopt;
        }
        std::optional<std::vector<ov::Layout>> output_layouts = m_metadata->get_output_layouts();
        OPENVINO_ASSERT(output_layouts.has_value(),
                        "The metadata version received at import supports input layouts, but it doesn't support output "
                        "layouts. Either both or none should be supported");

        return std::make_pair<>(input_layouts.value(), output_layouts.value());
    }

    std::optional<std::string> extract_compiler_compatibility_descriptor() const override {
        const std::optional<std::string_view> compatibility_descriptor = m_metadata->get_compatibility_descriptor();
        // Convert the descriptor to an owning string before the metadata is potentially destroyed
        return compatibility_descriptor.has_value()
                   ? std::make_optional<>(std::string(compatibility_descriptor.value()))
                   : std::nullopt;
    }

    std::optional<BlobType> extract_blob_type() const override {
        return m_metadata->get_blob_type();
    }

    /**
     * @brief Registers the compiler version inside the configuration attribute if the version is found within the
     * metadata.
     */
    void register_compiler_version() {
        std::optional<uint32_t> compiler_version = m_metadata->get_compiler_version();
        if (compiler_version.has_value()) {
            m_config.update(ov::intel_npu::compiler_version.name(), std::to_string(compiler_version.value()));
            m_logger.debug("Imported model was compiled with compiler version: %u.%u",
                           ONEAPI_VERSION_MAJOR(compiler_version.value()),
                           ONEAPI_VERSION_MINOR(compiler_version.value()));
        }
    }

    /**
     * @brief The whole compiler payload. Init schedules include if weights separation was used.
     */
    ov::Tensor m_compiler_payload;
    std::unique_ptr<MetadataBase> m_metadata;
};

}  // namespace

namespace intel_npu {

IBlobFormatImporter::IBlobFormatImporter(const std::shared_ptr<const ov::Model>& original_model,
                                         const Config& config,
                                         const Logger& logger)
    : m_config(config),
      m_logger(logger),
      m_original_model(original_model) {}

std::shared_ptr<IGraph> IBlobFormatImporter::create_graph(const ov::SoPtr<IEngineBackend>& backend,
                                                          const std::string_view network_name,
                                                          const std::shared_ptr<ov::ICore>& core,
                                                          const VCLFunctionTableProvider& vclFunctionsProvider) {
    OV_ITT_TASK_CHAIN(PARSE_AND_CREATE_GRAPH, itt::domains::NPUPlugin, "IBlobFormatImporter", "create_graph");
    m_logger.debug("Creating a graph");

    OV_ITT_TASK_NEXT(PARSE_AND_CREATE_GRAPH, "decrypt_schedules");
    decrypt_schedules();

    OV_ITT_TASK_NEXT(PARSE_AND_CREATE_GRAPH, "extract_main_schedule");
    const ov::Tensor main_schedule = extract_main_schedule();

    OV_ITT_TASK_NEXT(PARSE_AND_CREATE_GRAPH, "extract_init_schedules");
    const std::optional<std::vector<ov::Tensor>> init_schedules = extract_init_schedules();
    m_batch_size = extract_batch_size();

    OV_ITT_TASK_NEXT(PARSE_AND_CREATE_GRAPH, "get_parser");
    m_logger.trace("Creating the parser");
    ParserFactory parserFactory;
    auto parser = parserFactory.getParser(backend->getInitStructs(), vclFunctionsProvider, m_config.get<PERF_COUNT>());

    std::variant<std::monostate, std::shared_ptr<const ov::Model>, std::pair<std::string, std::shared_ptr<ov::ICore>>>
        weights_source;
    if (init_schedules.has_value()) {
        if (m_original_model) {
            weights_source = std::move(m_original_model);
        } else if (!m_config.get<WEIGHTS_PATH>().empty()) {
            weights_source = std::make_pair<>(m_config.get<WEIGHTS_PATH>(), core);
        } else {
            OPENVINO_THROW("Attempted to load a weightless compiled model, but no weights have been provided");
        }
    }

    OV_ITT_TASK_NEXT(PARSE_AND_CREATE_GRAPH, "parse");
    m_logger.trace("Calling the parser");
    m_graph = parser->parse(main_schedule,
                            m_config,
                            std::move(weights_source),
                            init_schedules,
                            extract_compiler_compatibility_descriptor(),
                            extract_blob_type());

    m_graph->update_network_name(network_name);
    blob_format_importer_utils::validate_main_schedule_descriptors(m_graph->get_metadata());
    blob_format_importer_utils::validate_batch_size(m_graph->get_metadata(), m_batch_size);
    if (m_batch_size.has_value() && m_batch_size.value() > 0) {
        // Initial batch setup for static cases
        m_graph->set_batch_size(m_batch_size.value());
    }

    return m_graph;
}

std::shared_ptr<ov::Model> IBlobFormatImporter::create_dummy_model() const {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "IBlobFormatImporter::create_dummy_model");
    m_logger.debug("Creating a dummy ov::Model");

    OPENVINO_ASSERT(m_graph != nullptr, "Invalid state");

    const std::optional<std::pair<std::vector<ov::Layout>, std::vector<ov::Layout>>> layouts = extract_layouts();
    return ::create_dummy_model(m_graph->get_metadata().inputs,
                                m_graph->get_metadata().outputs,
                                m_batch_size,
                                layouts.has_value() ? std::make_optional<>(layouts->first) : std::nullopt,
                                layouts.has_value() ? std::make_optional<>(layouts->second) : std::nullopt);
}

Config IBlobFormatImporter::get_config() const {
    return m_config;
}

namespace blob_format_importer_factory {

std::unique_ptr<IBlobFormatImporter> create(BlobSource& npu_formatted_blob,
                                            const bool is_raw_blob,
                                            const std::shared_ptr<const ov::Model>& original_model,
                                            const Config& config,
                                            const std::shared_ptr<IDevice>& device) {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "blob_format_importer_factory::create");
    const size_t input_size = npu_formatted_blob.get_remaining_size();
    OPENVINO_ASSERT(input_size > 0, EMPTY_BLOB_MESSAGE);

    const Logger logger(HANDLER_FACTORY_LOGGER_NAME.data(), config.get<LOG_LEVEL>());
    if (is_raw_blob) {
        logger.info(BLOB_COMPATIBILITY_SKIPPED_MESSAGE.data());

        logger.debug("Creating a raw blob format import handler using the factory");
        return std::make_unique<RawBlobImporter>(npu_formatted_blob, original_model, config);
    }

    // The V1 format is identified by some magic bytes at the end of the input
    OPENVINO_ASSERT(input_size >= MAGIC_BYTES.size(), BLOB_SIZE_SMALLER_THAN_MAGIC);

    const size_t compiler_payload_beginning = npu_formatted_blob.tellg();

    // A container holds several complete blobs, each one imported as if it was received on its own
    if (const std::optional<std::vector<ContainerEntry>> entries = read_container_directory(npu_formatted_blob)) {
        logger.info("The blob is a container of %zu entries", entries->size());
        const ContainerEntry& entry = entries->at(select_container_entry(entries.value(), device, logger));
        logger.debug("Importing the container entry found at offset %llu", entry.offset);

        npu_formatted_blob.seekg(compiler_payload_beginning + entry.offset, std::ios::beg);
        ov::Tensor entry_blob;
        if (npu_formatted_blob.is_contiguous()) {
            entry_blob = npu_formatted_blob.create_roi_tensor(entry.size);
        } else {
            entry_blob = allocate_aligned_tensor(entry.size);
            npu_formatted_blob.read_into_buffer(entry_blob.data(), entry.size);
        }

        // The importer only reads from this source while it is being constructed
        BlobSource entry_source(entry_blob, config.get<LOG_LEVEL>());
        return create(entry_source, false, original_model, config);
    }

    npu_formatted_blob.seekg(-static_cast<int>(MAGIC_BYTES.size()), std::ios::end);

    std::string blob_magic_bytes(MAGIC_BYTES.size(), 0);
    npu_formatted_blob.read_into_buffer(blob_magic_bytes.data(), MAGIC_BYTES.size());

    OPENVINO_ASSERT(MAGIC_BYTES == blob_magic_bytes, MISSING_METADATA_MESSAGE);
    npu_formatted_blob.seekg(compiler_payload_beginning, std::ios::beg);

    logger.debug("Creating a blob format v1 import handler using the factory");
    return std::make_unique<BlobFormatV1Importer>(npu_formatted_blob, original_model, config);
}

}  // namespace blob_format_importer_factory
namespace blob_format_importer_utils {

void validate_main_schedule_descriptors(const NetworkMetadata& metadata) {
    auto check_descriptors = [](const std::vector<IODescriptor>& descriptors) {
        for (const IODescriptor& descriptor : descriptors) {
            OPENVINO_ASSERT(!descriptor.isInitInputWeights && !descriptor.isInitOutputWeights,
                            "The I/O descriptor \"",
                            descriptor.nameFromCompiler,
                            "\" of the main schedule is marked as an init schedule weights descriptor");
        }
    };

    check_descriptors(metadata.inputs);
    check_descriptors(metadata.outputs);
}

void validate_batch_size(const NetworkMetadata& metadata, const std::optional<int64_t>& batch_size) {
    if (!batch_size.has_value()) {
        return;
    }

    // Any non-positive value other than the dynamic batch marker cannot be produced by a valid export.
    OPENVINO_ASSERT(batch_size.value() > 0 || batch_size.value() == utils::DYNAMIC_BATCH_SIZE,
                    "The blob metadata declares an invalid batch size: ",
                    batch_size.value());

    // The schedule is compiled with a batch of 1 for both a static and a dynamic batch handled by the plugin. The
    // plugin runs it once per batch slice, advancing the I/O buffers by one slice per execution, so a descriptor which
    // is not batched would be written out of bounds when the actual batch is greater than 1.
    const std::string declared_batch_size = batch_size.value() == utils::DYNAMIC_BATCH_SIZE
                                                ? "a dynamic batch size"
                                                : "a batch size of " + std::to_string(batch_size.value());

    auto check_descriptors = [&declared_batch_size](const std::vector<IODescriptor>& descriptors, const char* kind) {
        for (const IODescriptor& descriptor : descriptors) {
            // States and shape tensors cannot be combined with the plugin batching: models with variables or with
            // dynamic dimensions other than the batch are compiled by the compiler as a whole
            OPENVINO_ASSERT(!descriptor.isStateInput && !descriptor.isStateOutput && !descriptor.isShapeTensor,
                            "The blob metadata declares ",
                            declared_batch_size,
                            ", but the ",
                            kind,
                            " \"",
                            descriptor.nameFromCompiler,
                            "\" is a ",
                            descriptor.isShapeTensor ? "shape tensor" : "state",
                            ", which is not supported when batching is handled by the plugin");

            // The weights of the main schedule have nothing to do with the batch. The init schedule weights are
            // rejected by "validate_main_schedule_descriptors".
            if (descriptor.isMainInputWeights) {
                continue;
            }

            const ov::PartialShape& shape = descriptor.shapeFromCompiler;
            // Every descriptor must have a static batch of 1: a dynamic rank, a scalar or a dynamic batch dimension
            // means there is no batch slice to advance over. Dynamic dimensions other than the batch are accepted.
            OPENVINO_ASSERT(shape.rank().is_static() && shape.size() > 0 && shape[utils::BATCH_AXIS].is_static() &&
                                static_cast<size_t>(shape[utils::BATCH_AXIS].get_length()) == utils::DEFAULT_BATCH_SIZE,
                            "The blob metadata declares ",
                            declared_batch_size,
                            ", but the ",
                            kind,
                            " \"",
                            descriptor.nameFromCompiler,
                            "\" was compiled with the shape ",
                            shape.to_string(),
                            ". Batching on the plugin requires a batch of 1 in the compiled schedule");
        }
    };

    check_descriptors(metadata.inputs, "input");
    check_descriptors(metadata.outputs, "output");
}

}  // namespace blob_format_importer_utils

}  // namespace intel_npu
