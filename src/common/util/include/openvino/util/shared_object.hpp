// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief A header file for definition of abstraction over platform specific shared objects
 * @file shared_object.hpp
 */

#pragma once

#include <filesystem>
#include <memory>

namespace ov::util {

/**
 * @brief Loads a library with the name specified.
 * @param path Full or relative path to the plugin library
 * @return Reference to shared object
 */
std::shared_ptr<void> load_shared_object(const std::filesystem::path& path);

/**
 * @brief Searches for a function symbol in the loaded module
 * @param shared_object shared object reference
 * @param symbol_name Name of the function to find
 * @return A pointer to the function if found
 * @throws Exception if the function is not found
 */
void* get_symbol(const std::shared_ptr<void>& shared_object, const char* symbol_name);

/**
 * @brief Resolves the canonical OS module base that contains the given address, without pinning it
 * @param address_in_library Any address (e.g. a function pointer) that belongs to the shared object
 * @return OS module base of the shared object: dli_fbase on Linux, HMODULE on Windows
 * @throws std::runtime_error if the shared object cannot be resolved
 */
const void* get_shared_object_base(const void* address_in_library);

/**
 * @brief True if `address` belongs to the shared object `shared_object` itself, not to one of its dependencies
 * @param shared_object shared object reference
 * @param address Any address (e.g. a function pointer) that belongs to a shared object
 * @return false if the object behind the address cannot be resolved
 */
bool is_address_in_shared_object(const std::shared_ptr<void>& shared_object, const void* address);

/**
 * @brief Pins the shared object that contains the given address so that it is never unloaded
 * for the rest of the process lifetime, even if all handles returned by load_shared_object are released.
 * @param address_in_library Any address (e.g. a function pointer) that belongs to the shared object to pin
 * @return Canonical OS module base of the pinned shared object (independent of the path it was loaded from)
 * @throws std::runtime_error if the shared object cannot be resolved or pinned
 */
const void* pin_shared_object(const void* address_in_library);
}  // namespace ov::util
