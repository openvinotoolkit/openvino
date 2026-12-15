// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsl/dsl_model.hpp"

namespace intel_npu::dsl {

namespace {

struct FilesHandle {
    std::shared_ptr<PackageFiles> files;
};

int getFile(void* ctx, const char* name, const void** data, std::uint64_t* bytes) {
    return static_cast<FilesHandle*>(ctx)->files->find(name, *data, *bytes) ? NPUDSL_OK : NPUDSL_ENOTFOUND;
}

void releaseFiles(void* ctx) {
    delete static_cast<FilesHandle*>(ctx);
}

}  // namespace

DslModel::DslModel(std::shared_ptr<const RunnerLib> lib, std::shared_ptr<PackageFiles> files, ov::ICore* core)
    : m_lib(std::move(lib)) {
    const auto& api = m_lib->api();
    char err[1024] = {};

    // the runner reads model.json, the kernel ELFs and blobs and the weights from the package's own files
    npudsl_files hostFiles{};
    hostFiles.struct_size = sizeof(hostFiles);
    hostFiles.ctx = new FilesHandle{files};
    hostFiles.get = &getFile;
    hostFiles.release = &releaseFiles;
    const std::string label = files->label();
    hostFiles.label = label.c_str();
    npudsl_model* manifest = nullptr;
    if (api.model_load_files(&hostFiles, &manifest, err, sizeof(err)) != NPUDSL_OK) {
        OPENVINO_THROW("DSL: ", label, ": ", err);
    }
    try {
        m_info.struct_size = sizeof(m_info);
        OPENVINO_ASSERT(api.model_get_info(manifest, &m_info) == NPUDSL_OK, "DSL: ", label, ": no model info");
        if (!m_info.prefill_tokens) {
            m_info.prefill_tokens = m_info.max_tokens;
        }
        DeviceSpec spec;
        spec.deviceKey = m_info.device_key;
        spec.tiles = m_info.tiles;
        spec.core = core;
        m_device = std::make_unique<DslDevice>(std::move(spec));

        npudsl_runner_options options{};
        options.struct_size = sizeof(options);
        options.device_ctx = const_cast<npudsl_device_ops*>(&m_device->ops());  // copied by the runner during create
        if (api.runner_create(manifest, &options, &m_handle, err, sizeof(err)) != NPUDSL_OK) {
            OPENVINO_THROW("DSL: cannot create the runner for '", m_info.name, "': ", err);
        }
        checkRunner(*m_lib, m_handle, api.runner_load_package(m_handle, nullptr), "load the weights");
    } catch (...) {
        api.model_free(manifest);
        if (m_handle) {
            api.runner_free(m_handle);  // the destructor does not run for a constructor that throws
        }
        throw;
    }
    api.model_free(manifest);
}

DslModel::~DslModel() {
    m_lib->api().runner_free(m_handle);
}

DslSession::DslSession(std::shared_ptr<DslModel> model) : m_model(std::move(model)) {
    const auto& api = m_model->lib().api();
    char err[1024] = {};
    npudsl_runner_options options{};
    options.struct_size = sizeof(options);
    options.share_model_with = m_model->handle();
    if (api.runner_create(nullptr, &options, &m_handle, err, sizeof(err)) != NPUDSL_OK) {
        OPENVINO_THROW("DSL: cannot create a session: ", err);
    }
    try {
        check(api.runner_prepare(m_handle), "prepare");
    } catch (...) {
        api.runner_free(m_handle);
        throw;
    }
}

DslSession::~DslSession() {
    api().runner_free(m_handle);
}

}  // namespace intel_npu::dsl
