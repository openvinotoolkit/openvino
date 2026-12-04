// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/npu_test_env_cfg.hpp"
#include "espcn_x2_model.hpp"
#include "openvino/core/attribute_visitor.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/openvino.hpp"

namespace ov::test::behavior {

// Precomputed TEMPLATE outputs from npu_host_compile_refs, copied by the build into OV_NPU_TESTS_BLOBS_PATH. File names
// carry the model fingerprint and the input hash, so a changed model or input never matches a stale reference.
class EspcnReference {
public:
    static ov::Tensor load(const std::string& modelName, const ov::Tensor& input) {
        const uint64_t fingerprint = modelHash(createESPCNX2ModelByName(modelName));
        const uint64_t inputHash = fnv1a64(input.data(), input.get_byte_size());
        std::string shape;
        for (const auto dim : input.get_shape()) {
            shape += (shape.empty() ? "" : "x") + std::to_string(dim);
        }
        const auto path =
            std::filesystem::path(ov::test::utils::NpuTestEnvConfig::getInstance().OV_NPU_TESTS_BLOBS_PATH) /
            ("ESPCN_x2_" + toHex(fingerprint) + "_in" + shape + "_" + toHex(inputHash) + ".bin");
        return read(path, fingerprint, inputHash);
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

    static constexpr char kMagic[8] = {'O', 'V', 'N', 'P', 'U', 'R', 'E', 'F'};
    static constexpr uint32_t kFormatVersion = 1;

    // Layout: magic, version, model hash, input hash, element type, rank, dims, byte size, raw output data.
    static ov::Tensor read(const std::filesystem::path& path, uint64_t fingerprint, uint64_t inputHash) {
        std::ifstream file(path, std::ios::binary);
        OPENVINO_ASSERT(file.is_open(),
                        "Missing precomputed TEMPLATE reference ",
                        path.string(),
                        "; the model or the test input changed, or the file was not deployed");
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
                            storedModelHash == fingerprint && storedInputHash == inputHash && typeNameSize < 16,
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
};

}  // namespace ov::test::behavior
