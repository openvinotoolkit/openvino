// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "common/npu_test_env_cfg.hpp"
#include "common_test_utils/ov_plugin_cache.hpp"
#include "common_test_utils/test_constants.hpp"
#include "espcn_x2_model.hpp"
#include "openvino/core/attribute_visitor.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/openvino.hpp"

namespace ov::test::behavior {

// Reference outputs depend only on the reference compiled model and the input data, never on the NPU configuration
// under test, so each distinct input is inferred once per cache instance.
// With a model name, IE_NPU_TESTS_IMPORT_REF / IE_NPU_TESTS_EXPORT_REF read / write the outputs as files under
// IE_NPU_TESTS_DUMP_PATH; only pass it for TEMPLATE references, NPU outputs depend on the driver and compiler.
class EspcnReferenceCache {
public:
    using CompiledModelProvider = std::function<ov::CompiledModel()>;
    using ModelNameProvider = std::function<std::string()>;

    // TEMPLATE model compiled once per process and shared by all tests; throws ov::Exception if TEMPLATE is unavailable.
    static ov::CompiledModel getCompiledModel(const std::string& modelName) {
        static ReferenceModels models;
        std::lock_guard<std::mutex> lock(models.mutex);
        auto it = models.compiled.find(modelName);
        if (it == models.compiled.end()) {
            auto compiledModel =
                models.core.compile_model(createESPCNX2ModelByName(modelName), ov::test::utils::DEVICE_TEMPLATE);
            it = models.compiled.emplace(modelName, std::move(compiledModel)).first;
        }
        return it->second;
    }

    // The provider is resolved on the first cache miss, so the reference model is only compiled when needed.
    explicit EspcnReferenceCache(CompiledModelProvider provider, ModelNameProvider storeModelName = {})
        : _provider(std::move(provider)),
          _storeModelName(std::move(storeModelName)) {}

    // Thread-safe; concurrent lookups of the same input wait for a single reference inference.
    ov::Tensor getOutput(const ov::Tensor& input) {
        const Key key{input.get_shape().to_string(), fnv1a64(input.data(), input.get_byte_size())};

        std::promise<ov::Tensor> promise;
        std::shared_future<ov::Tensor> output;
        bool owner = false;
        {
            std::lock_guard<std::mutex> lock(_mutex);
            auto [it, inserted] = _outputs.try_emplace(key);
            if (inserted) {
                it->second = promise.get_future().share();
                owner = true;
            }
            output = it->second;
        }

        if (owner) {
            try {
                promise.set_value(resolve(input, std::get<1>(key)));
            } catch (...) {
                promise.set_exception(std::current_exception());
            }
        }
        return output.get();
    }

private:
    // Portable across compilers and runs, unlike std::hash, so file names match on every machine.
    static uint64_t fnv1a64(const void* data, size_t size, uint64_t hash = 0xcbf29ce484222325ULL) {
        const auto* bytes = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < size; ++i) {
            hash ^= bytes[i];
            hash *= 0x100000001b3ULL;
        }
        return hash;
    }

    class ModelHasher : public ov::AttributeVisitor {
    public:
        uint64_t hash = fnv1a64(nullptr, 0);

        void mix(std::string_view text) {
            hash = fnv1a64(text.data(), text.size(), hash);
            hash = fnv1a64("\0", 1, hash);
        }
        template <class T>
        void mixValue(const T& value) {
            hash = fnv1a64(&value, sizeof(value), hash);
        }

        void on_adapter(const std::string& name, ov::ValueAccessor<void>&) override {
            mix(name);
        }
        void on_adapter(const std::string& name, ov::ValueAccessor<std::string>& adapter) override {
            mix(name);
            mix(adapter.get());
        }
        void on_adapter(const std::string& name, ov::ValueAccessor<bool>& adapter) override {
            mix(name);
            mixValue(adapter.get());
        }
        void on_adapter(const std::string& name, ov::ValueAccessor<int64_t>& adapter) override {
            mix(name);
            mixValue(adapter.get());
        }
        void on_adapter(const std::string& name, ov::ValueAccessor<double>& adapter) override {
            mix(name);
            mixValue(adapter.get());
        }
        void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<int64_t>>& adapter) override {
            mix(name);
            for (const auto value : adapter.get()) {
                mixValue(value);
            }
        }
    };

    // Covers op types, attributes, connectivity, ranks and constant data. Dynamic bounds are left out because they do
    // not change the output for a concrete input, so model variants that differ only in bounds share references.
    static uint64_t modelHash(const std::shared_ptr<ov::Model>& model) {
        ModelHasher hasher;
        std::unordered_map<const ov::Node*, size_t> index;
        for (const auto& node : model->get_ordered_ops()) {
            index.emplace(node.get(), index.size());
            hasher.mix(node->get_type_info().name);
            hasher.mix(node->get_type_info().version_id ? node->get_type_info().version_id : "");
            for (const auto& input : node->inputs()) {
                hasher.mixValue(index.at(input.get_source_output().get_node()));
                hasher.mixValue(input.get_source_output().get_index());
            }
            for (const auto& output : node->outputs()) {
                hasher.mix(output.get_element_type().to_string());
                hasher.mixValue(output.get_partial_shape().rank().get_length());
            }
            if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
                hasher.mix(constant->get_shape().to_string());
                hasher.hash = fnv1a64(constant->get_data_ptr(), constant->get_byte_size(), hasher.hash);
            } else if (!ov::is_type<ov::op::v0::Parameter>(node)) {
                node->visit_attributes(hasher);
            }
        }
        return hasher.hash;
    }

    static std::string toHex(uint64_t value) {
        std::ostringstream os;
        os << std::hex << std::setw(16) << std::setfill('0') << value;
        return os.str();
    }

    std::filesystem::path storePath(const ov::Tensor& input, uint64_t inputHash) {
        if (!_modelHash) {
            _modelHash = modelHash(createESPCNX2ModelByName(_storeModelName()));
        }
        std::string shape;
        for (const auto dim : input.get_shape()) {
            shape += (shape.empty() ? "" : "x") + std::to_string(dim);
        }
        const auto fileName = "ESPCN_x2_" + toHex(*_modelHash) + "_in" + shape + "_" + toHex(inputHash) + ".bin";
        return std::filesystem::path(ov::test::utils::NpuTestEnvConfig::getInstance().IE_NPU_TESTS_DUMP_PATH) /
               fileName;
    }

    static constexpr char kMagic[8] = {'O', 'V', 'N', 'P', 'U', 'R', 'E', 'F'};
    static constexpr uint32_t kFormatVersion = 1;

    // Layout: magic, version, model hash, input hash, element type, rank, dims, byte size, raw output data.
    void writeReference(const std::filesystem::path& path, const ov::Tensor& output, uint64_t inputHash) const {
        if (path.has_parent_path()) {
            std::filesystem::create_directories(path.parent_path());
        }
        // Write to a unique temporary file and rename, so an interrupted or concurrent export never leaves a
        // truncated file under the final name.
        auto tmpPath = path;
        tmpPath += ".tmp" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "_" +
                   std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()));
        {
            std::ofstream file(tmpPath, std::ios::binary | std::ios::trunc);
            const auto writeValue = [&file](const auto& value) {
                file.write(reinterpret_cast<const char*>(&value), sizeof(value));
            };
            const auto typeName = output.get_element_type().to_string();
            file.write(kMagic, sizeof(kMagic));
            writeValue(kFormatVersion);
            writeValue(*_modelHash);
            writeValue(inputHash);
            writeValue(static_cast<uint32_t>(typeName.size()));
            file.write(typeName.data(), typeName.size());
            writeValue(static_cast<uint32_t>(output.get_shape().size()));
            for (const auto dim : output.get_shape()) {
                writeValue(static_cast<uint64_t>(dim));
            }
            writeValue(static_cast<uint64_t>(output.get_byte_size()));
            file.write(static_cast<const char*>(output.data()), output.get_byte_size());
            if (!file) {
                std::filesystem::remove(tmpPath);
                OPENVINO_THROW("Failed to write reference file ", tmpPath.string());
            }
        }
        std::error_code error;
        std::filesystem::rename(tmpPath, path, error);
        if (error) {
            std::filesystem::remove(tmpPath);
            OPENVINO_ASSERT(std::filesystem::exists(path),
                            "Failed to move reference file to ",
                            path.string(),
                            ": ",
                            error.message());
        }
    }

    // Returns nullopt when the file is missing; a present but invalid file is an error, never silently ignored.
    std::optional<ov::Tensor> readReference(const std::filesystem::path& path, uint64_t inputHash) const {
        std::ifstream file(path, std::ios::binary);
        if (!file.is_open()) {
            return std::nullopt;
        }
        const auto readValue = [&file](auto& value) {
            file.read(reinterpret_cast<char*>(&value), sizeof(value));
        };
        char magic[sizeof(kMagic)] = {};
        uint32_t version = 0;
        uint64_t storedModelHash = 0;
        uint64_t storedInputHash = 0;
        uint32_t typeNameSize = 0;
        file.read(magic, sizeof(magic));
        readValue(version);
        readValue(storedModelHash);
        readValue(storedInputHash);
        readValue(typeNameSize);
        OPENVINO_ASSERT(file && std::equal(magic, magic + sizeof(magic), kMagic) && version == kFormatVersion &&
                            storedModelHash == *_modelHash && storedInputHash == inputHash && typeNameSize < 16,
                        "Invalid reference file header: ",
                        path.string());
        std::string typeName(typeNameSize, '\0');
        file.read(typeName.data(), typeNameSize);
        uint32_t rank = 0;
        readValue(rank);
        OPENVINO_ASSERT(file && rank <= 8, "Invalid reference file shape: ", path.string());
        ov::Shape shape(rank);
        for (auto& dim : shape) {
            uint64_t value = 0;
            readValue(value);
            dim = static_cast<size_t>(value);
        }
        uint64_t byteSize = 0;
        readValue(byteSize);
        OPENVINO_ASSERT(file, "Truncated reference file header: ", path.string());
        ov::Tensor output(ov::element::Type(typeName), shape);
        OPENVINO_ASSERT(byteSize == output.get_byte_size(), "Reference file size mismatch: ", path.string());
        file.read(static_cast<char*>(output.data()), output.get_byte_size());
        OPENVINO_ASSERT(file && file.peek() == std::ifstream::traits_type::eof(),
                        "Truncated or oversized reference file: ",
                        path.string());
        return output;
    }

    static void printReference(std::string_view action, const std::filesystem::path& path, const ov::Tensor& output) {
        std::ostringstream os;
        os << "[ REFERENCE ] " << action << " " << path.string() << " type=" << output.get_element_type()
           << " shape=" << output.get_shape();
        if (output.get_element_type() == ov::element::f32 && output.get_size() > 0) {
            const auto* data = output.data<const float>();
            const auto [minIt, maxIt] = std::minmax_element(data, data + output.get_size());
            double sum = 0.0;
            for (size_t i = 0; i < output.get_size(); ++i) {
                sum += data[i];
            }
            os << " min=" << *minIt << " max=" << *maxIt << " mean=" << sum / output.get_size() << " first=[";
            for (size_t i = 0; i < std::min<size_t>(output.get_size(), 8); ++i) {
                os << (i ? ", " : "") << data[i];
            }
            os << "]";
        }
        std::cout << os.str() << std::endl;
    }

    // Reference inferences run one at a time on a single request, so a reference is never produced concurrently.
    ov::Tensor resolve(const ov::Tensor& input, uint64_t inputHash) {
        std::lock_guard<std::mutex> lock(_inferMutex);
        const auto& cfg = ov::test::utils::NpuTestEnvConfig::getInstance();
        const bool useStore = _storeModelName && (cfg.IE_NPU_TESTS_IMPORT_REF || cfg.IE_NPU_TESTS_EXPORT_REF);
        const auto path = useStore ? storePath(input, inputHash) : std::filesystem::path{};
        if (useStore && cfg.IE_NPU_TESTS_IMPORT_REF) {
            if (auto stored = readReference(path, inputHash)) {
                printReference("imported", path, *stored);
                return *stored;
            }
            std::cout << "[ REFERENCE ] " << path.string() << " not found, inferring on the reference device"
                      << std::endl;
        }

        if (!_request) {
            _request = _provider().create_infer_request();
        }
        _request.set_input_tensor(input);
        _request.infer();
        const auto result = _request.get_output_tensor();
        ov::Tensor copy(result.get_element_type(), result.get_shape());
        result.copy_to(copy);

        if (useStore && cfg.IE_NPU_TESTS_EXPORT_REF) {
            writeReference(path, copy, inputHash);
            printReference("exported", path, copy);
        }
        return copy;
    }

    struct ReferenceModels {
        ReferenceModels() {
#if !defined(OPENVINO_STATIC_LIBRARY) && !defined(USE_STATIC_IE)
            ov::test::utils::register_template_plugin(core);
#endif  // !OPENVINO_STATIC_LIBRARY && !USE_STATIC_IE
        }

        ov::Core core;
        std::mutex mutex;
        std::map<std::string, ov::CompiledModel> compiled;
    };

    // Input shape and hash of the input bytes.
    using Key = std::tuple<std::string, uint64_t>;

    CompiledModelProvider _provider;
    ModelNameProvider _storeModelName;
    std::mutex _inferMutex;
    ov::InferRequest _request;
    std::optional<uint64_t> _modelHash;
    std::mutex _mutex;
    std::map<Key, std::shared_future<ov::Tensor>> _outputs;
};

}  // namespace ov::test::behavior
