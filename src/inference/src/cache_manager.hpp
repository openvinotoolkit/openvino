// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief This is a header file for the OpenVINO Cache Manager class C++ API
 *
 * @file cache_manager.hpp
 */
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <system_error>
#include <variant>

#include "openvino/core/except.hpp"
#include "openvino/runtime/icache_manager.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/runtime/tensor.hpp"
#include "openvino/util/file_util.hpp"
#include "openvino/util/mmap_object.hpp"
#include "openvino/util/parallel_read_streambuf.hpp"

namespace ov {

/**
 * @brief File storage-based Implementation of ICacheManager
 *
 * Uses simple file for read/write cached models.
 *
 */
class FileStorageCacheManager final : public ICacheManager {
    std::filesystem::path m_cache_path;

    std::filesystem::path get_blob_file(const std::string& blob_hash) const {
        return m_cache_path / (blob_hash + ".blob");
    }

public:
    /**
     * @brief Constructor
     *
     */
    FileStorageCacheManager(std::filesystem::path cache_path) : m_cache_path(std::move(cache_path)) {
        util::create_directory_recursive(m_cache_path);
    }

private:
    void write_cache_entry(const std::string& id, StreamWriter writer) override {
        // Fix the bug caused by pugixml, which may return unexpected results if the locale is different from "C".
        ScopedLocale plocal_C(LC_ALL, "C");
        const auto blob_path = get_blob_file(id);

        std::random_device random_device;
        const auto unique_suffix = (static_cast<std::uint64_t>(random_device()) << 32U) | random_device();
        struct TempFile {
            std::filesystem::path path;
            ~TempFile() {
                std::error_code ignored;
                std::filesystem::remove(path, ignored);
            }
        } temp{std::filesystem::path{blob_path} += ".tmp." + std::to_string(unique_suffix)};

        std::ofstream stream;
        stream.exceptions(std::ios_base::failbit | std::ios_base::badbit);
        stream.open(temp.path, std::ios_base::binary);
        writer(stream);
        stream.close();
        std::filesystem::permissions(temp.path,
                                     std::filesystem::perms::owner_read | std::filesystem::perms::group_read);

        std::error_code ignored;
        std::filesystem::permissions(blob_path,
                                     std::filesystem::perms::owner_write,
                                     std::filesystem::perm_options::add,
                                     ignored);
        std::error_code move_error;
        std::filesystem::rename(temp.path, blob_path, move_error);
        OPENVINO_ASSERT(!move_error || ov::util::file_exists(blob_path),
                        "Cannot store cache blob ",
                        blob_path,
                        ": ",
                        move_error.message());
    }

    void read_cache_entry(const std::string& id, bool enable_mmap, StreamReader reader) override {
        // Fix the bug caused by pugixml, which may return unexpected results if the locale is different from "C".
        ScopedLocale plocal_C(LC_ALL, "C");
        const auto blob_path = get_blob_file(id);
        if (ov::util::file_exists(blob_path)) {
            if (enable_mmap) {
                CompiledBlobVariant compiled_blob{std::in_place_index<0>, ov::read_tensor_data(blob_path)};
                reader(compiled_blob);
            } else {
                ov::util::ParallelReadStreamBuf par_buf(blob_path);
                std::istream stream(&par_buf);
                CompiledBlobVariant compiled_blob{std::in_place_index<1>, std::ref(stream)};
                reader(compiled_blob);
            }
        }
    }

    void remove_cache_entry(const std::string& id) override {
        const auto blob_path = get_blob_file(id);
        if (ov::util::file_exists(blob_path)) {
            std::ignore = std::filesystem::remove(blob_path);
        }
    }
};
}  // namespace ov
