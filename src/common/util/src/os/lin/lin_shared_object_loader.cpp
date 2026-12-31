// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <dlfcn.h>

#include <iostream>
#include <sstream>

#include "openvino/util/file_util.hpp"
#include "openvino/util/shared_object.hpp"

namespace ov::util {
std::shared_ptr<void> load_shared_object(const std::filesystem::path& path) {
    auto shared_object = std::shared_ptr<void>{dlopen(path.c_str(), RTLD_NOW), [](void* shared_object) {
                                                   if (shared_object != nullptr) {
                                                       if (0 != dlclose(shared_object)) {
                                                           std::cerr << "dlclose failed";
                                                           if (auto error = dlerror()) {
                                                               std::cerr << ": " << error;
                                                           }
                                                           std::cerr << std::endl;
                                                       }
                                                   }
                                               }};
    if (!shared_object) {
        std::stringstream ss;
        ss << "Cannot load library " << path;
        if (auto error = dlerror()) {
            ss << ": " << error;
        }
        throw std::runtime_error(ss.str());
    }
    return shared_object;
}

void* get_symbol(const std::shared_ptr<void>& shared_object, const char* symbol_name) {
    if (!shared_object) {
        std::stringstream ss;
        ss << "Cannot get '" << symbol_name << "' content from unknown library!";
        throw std::runtime_error(ss.str());
    }
    void* proc_addr = nullptr;
    proc_addr = dlsym(shared_object.get(), symbol_name);
    if (proc_addr == nullptr) {
        std::stringstream ss;
        ss << "dlSym cannot locate method '" << symbol_name << "': " << dlerror();
        throw std::runtime_error(ss.str());
    }
    return proc_addr;
}

bool is_address_in_shared_object(const std::shared_ptr<void>& shared_object, const void* address) {
    Dl_info info{};
    if (!shared_object || address == nullptr || dladdr(address, &info) == 0 || info.dli_fname == nullptr) {
        return false;
    }
    // RTLD_NOLOAD: a handle of the object that defines the address, without loading it again. Its dependencies get one
    // only under their own names, so the comparison tells the object from the libraries it depends on.
    void* owner = dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD);
    if (owner == nullptr) {
        return false;
    }
    const bool same = owner == shared_object.get();
    dlclose(owner);
    return same;
}

const void* get_shared_object_base(const void* address_in_library) {
    Dl_info info{};
    if (address_in_library == nullptr || dladdr(address_in_library, &info) == 0 || info.dli_fbase == nullptr) {
        throw std::runtime_error("Cannot resolve shared object of an address");
    }
    return info.dli_fbase;
}

const void* pin_shared_object(const void* address_in_library) {
    Dl_info info{};
    if (address_in_library == nullptr || dladdr(address_in_library, &info) == 0 || info.dli_fname == nullptr ||
        info.dli_fbase == nullptr) {
        throw std::runtime_error("Cannot resolve shared object to pin");
    }
    // RTLD_NOLOAD: only take a reference to the already loaded object.
    // RTLD_NODELETE: the object is never unloaded, even after all dlclose() calls (guarded: not every C library
    // defines it).
    // The returned handle is intentionally never closed.
    int flags = RTLD_NOW | RTLD_NOLOAD;
#ifdef RTLD_NODELETE
    flags |= RTLD_NODELETE;
#endif
    void* pinned = dlopen(info.dli_fname, flags);
    if (pinned == nullptr) {
        std::stringstream ss;
        ss << "Cannot pin shared object " << info.dli_fname;
        if (auto error = dlerror()) {
            ss << ": " << error;
        }
        throw std::runtime_error(ss.str());
    }
    return info.dli_fbase;
}
}  // namespace ov::util
