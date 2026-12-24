// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_profiling.hpp"

#include <ze_graph_profiling_ext.h>

#include <exception>

#include "intel_npu/utils/zero/idriver.hpp"
#include "intel_npu/utils/zero/iext_tables.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"

namespace intel_npu {
namespace zeroProfiling {

namespace {

// The destructors must not throw, the failure of a release is only reported. Reporting must not throw either.
void report_release_failure(const char* what, const char* detail) noexcept {
    try {
        Logger::global().error("%s failed: %s", what, detail);
    } catch (...) {
    }
}

void report_release_failure(const char* what, const ze_result_t result) noexcept {
    try {
        Logger::global().error("%s failed %#X", what, static_cast<uint64_t>(result));
    } catch (...) {
    }
}

}  // namespace

/// @brief Type trait mapping from ZE data type to enum value
template <typename T>
struct ZeProfilingTypeId {};

template <>
struct ZeProfilingTypeId<ze_profiling_layer_info> {
    static const ze_graph_profiling_type_t value = ZE_GRAPH_PROFILING_LAYER_LEVEL;
};

template <>
struct ZeProfilingTypeId<ze_profiling_task_info> {
    static const ze_graph_profiling_type_t value = ZE_GRAPH_PROFILING_TASK_LEVEL;
};

template <>
struct ZeProfilingTypeId<uint8_t> {
    static const ze_graph_profiling_type_t value = ZE_GRAPH_PROFILING_RAW;
};

ProfilingPool::ProfilingPool(const std::shared_ptr<IContext>& context,
                             const std::shared_ptr<ze_graph_profiling_dditable_ext_curr_t>& profiling_ext,
                             void* graph_handle,
                             uint32_t profiling_count)
    : _context(context),
      _profiling_ext(profiling_ext),
      _graph_handle(static_cast<ze_graph_handle_t>(graph_handle)),
      _profiling_count(profiling_count) {}

bool ProfilingPool::create() {
    // A driver without the profiling extension has no profiling, which the caller reports as unavailable
    if (_profiling_ext->version() < ZE_PROFILING_DATA_EXT_VERSION_1_0) {
        return false;
    }

    auto ret = _profiling_ext->pfnProfilingPoolCreate(_graph_handle, _profiling_count, &_handle);
    return ((ZE_RESULT_SUCCESS == ret) && (_handle != nullptr));
}

ProfilingPool::~ProfilingPool() {
    try {
        if (_handle && _context->getHandle()) {
            const auto result = _profiling_ext->pfnProfilingPoolDestroy(_handle);
            if (result != ZE_RESULT_SUCCESS) {
                report_release_failure("pfnProfilingPoolDestroy", result);
            }
        }
    } catch (const std::exception& ex) {
        report_release_failure("pfnProfilingPoolDestroy", ex.what());
    } catch (...) {
        report_release_failure("pfnProfilingPoolDestroy", "unknown exception");
    }
}

ProfilingQuery::ProfilingQuery(const std::shared_ptr<IContext>& context,
                               const std::shared_ptr<IDevice>& device,
                               uint32_t index)
    : _context(context),
      _device(device),
      _profiling_ext(device->getDriver()->getExtTables()->getProfilingExt()),
      _index(index) {}

void ProfilingQuery::create(const std::shared_ptr<ProfilingPool>& profiling_pool) {
    OPENVINO_ASSERT(profiling_pool != nullptr, "The profiling pool of the query is missing");
    _profiling_pool =
        profiling_pool;  // store profiling pool to make sure it is keeped alive until profiling query is destroyed
    THROW_ON_FAIL_FOR_LEVELZERO("pfnProfilingQueryCreate",
                                _profiling_ext->pfnProfilingQueryCreate(_profiling_pool->_handle, _index, &_handle));
}

std::vector<ze_profiling_layer_info> ProfilingQuery::getLayerInfo() const {
    verifyProfilingProperties();
    return getData<ze_profiling_layer_info>();
}

void ProfilingQuery::queryGetData(const ze_graph_profiling_type_t profilingType,
                                  uint32_t* pSize,
                                  uint8_t* pData) const {
    if (_handle && pSize) {
        THROW_ON_FAIL_FOR_LEVELZERO("pfnProfilingQueryGetData",
                                    _profiling_ext->pfnProfilingQueryGetData(_handle, profilingType, pSize, pData));
    }
}

template <class ProfilingData>
std::vector<ProfilingData> ProfilingQuery::getData() const {
    ze_graph_profiling_type_t type = ZeProfilingTypeId<ProfilingData>::value;
    uint32_t size = 0;

    // Obtain the size of the buffer
    queryGetData(type, &size, nullptr);

    OPENVINO_ASSERT(size % sizeof(ProfilingData) == 0);

    // Allocate enough memory and copy the buffer
    std::vector<ProfilingData> profilingData(size / sizeof(ProfilingData));
    queryGetData(type, &size, reinterpret_cast<uint8_t*>(profilingData.data()));
    return profilingData;
}

template std::vector<uint8_t> ProfilingQuery::getData<uint8_t>() const;

void ProfilingQuery::getProfilingProperties(ze_device_profiling_data_properties_t* properties) const {
    if (_handle && properties) {
        THROW_ON_FAIL_FOR_LEVELZERO(
            "getProfilingProperties",
            _profiling_ext->pfnDeviceGetProfilingDataProperties(static_cast<ze_device_handle_t>(_device->getHandle()),
                                                                properties));
    }
}

void ProfilingQuery::verifyProfilingProperties() const {
    if (!_handle) {
        OPENVINO_THROW("No available profiling data.");
    }
    const auto stringifyVersion = [](auto version) -> std::string {
        return std::to_string(ZE_MAJOR_VERSION(version)) + "." + std::to_string(ZE_MINOR_VERSION(version));
    };

    ze_device_profiling_data_properties_t profProp = {};
    profProp.stype = ZE_STRUCTURE_TYPE_DEVICE_PROFILING_DATA_PROPERTIES;
    getProfilingProperties(&profProp);
    const auto currentProfilingVersion = ze_profiling_data_ext_version_t::ZE_PROFILING_DATA_EXT_VERSION_CURRENT;

    if (ZE_MAJOR_VERSION(profProp.extensionVersion) != ZE_MAJOR_VERSION(currentProfilingVersion)) {
        OPENVINO_THROW("Unsupported NPU driver.",
                       "Profiling API version: plugin: ",
                       stringifyVersion(currentProfilingVersion),
                       ", driver: ",
                       stringifyVersion(profProp.extensionVersion));
    }
    if (currentProfilingVersion > profProp.extensionVersion) {
        auto log = Logger::global().clone("NPUZeroProfilingQuery");
        log.warning("Outdated NPU driver detected. Some features might not be available! "
                    "Profiling API version: plugin: %s, driver: %s",
                    stringifyVersion(currentProfilingVersion).c_str(),
                    stringifyVersion(profProp.extensionVersion).c_str());
    }
}

ProfilingQuery::~ProfilingQuery() {
    try {
        if (_handle && _context->getHandle()) {
            const auto result = _profiling_ext->pfnProfilingQueryDestroy(_handle);
            if (result != ZE_RESULT_SUCCESS) {
                report_release_failure("pfnProfilingQueryDestroy", result);
            }
        }
    } catch (const std::exception& ex) {
        report_release_failure("pfnProfilingQueryDestroy", ex.what());
    } catch (...) {
        report_release_failure("pfnProfilingQueryDestroy", "unknown exception");
    }
}

NpuInferProfiling::NpuInferProfiling(const std::shared_ptr<IContext>& context,
                                     const std::shared_ptr<IDevice>& device,
                                     ov::log::Level loglevel)
    : _context(context),
      _loglevel(loglevel),
      _logger("NPUZeroInferProfiling", loglevel) {
    /// Fetch and store the device timer resolution
    _dev_properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
    THROW_ON_FAIL_FOR_LEVELZERO(
        "zeDeviceGetProperties",
        zeDeviceGetProperties(static_cast<ze_device_handle_t>(device->getHandle()), &_dev_properties));
    /// Request mem allocations
    ze_host_mem_alloc_desc_t desc = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
                                     nullptr,
                                     ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED};
    const auto context_handle = static_cast<ze_context_handle_t>(_context->getHandle());
    try {
        THROW_ON_FAIL_FOR_LEVELZERO(
            "zeMemAllocHost",
            zeMemAllocHost(context_handle,
                           &desc,
                           sizeof(uint64_t),
                           64,
                           &npu_ts_infer_start));  // align to 64 bytes to match npu l2 cache line size
        THROW_ON_FAIL_FOR_LEVELZERO(
            "zeMemAllocHost",
            zeMemAllocHost(context_handle,
                           &desc,
                           sizeof(uint64_t),
                           64,
                           &npu_ts_infer_end));  // alight to 64 bytes to match npu l2 cache line size
    } catch (...) {
        // the destructor does not run when the constructor throws, so the first buffer is freed here
        if (npu_ts_infer_start != nullptr) {
            const auto ze_ret = zeMemFree(context_handle, npu_ts_infer_start);
            if (ZE_RESULT_SUCCESS != ze_ret) {
                _logger.error("zeMemFree on npu_ts_infer_start failed %#X", uint64_t(ze_ret));
            }
            npu_ts_infer_start = nullptr;
        }
        throw;
    }
}

std::vector<ov::ProfilingInfo> NpuInferProfiling::getNpuInferStatistics() const {
    std::vector<ov::ProfilingInfo> npuPerfCounts;

    /// if the log isn't full/rolled over yet = skip reporting empty logs
    uint32_t stat_cnt = (_npu_infer_stats_cnt < _npu_infer_log_maxsize) ? _npu_infer_stats_cnt : _npu_infer_log_maxsize;
    if (stat_cnt != 0 && _loglevel >= ov::log::Level::WARNING) {
        /// Populate npuinferstatistics vector
        for (unsigned i = 0; i < stat_cnt; i++) {
            ov::ProfilingInfo info{};

            info.status = ov::ProfilingInfo::Status::EXECUTED;
            info.real_time = std::chrono::microseconds(convertCCtoUS(_npu_infer_duration_log[i]));
            info.cpu_time = std::chrono::microseconds(convertCCtoUS(_npu_infer_duration_log[i]));
            info.node_name = std::to_string(i);
            info.exec_type = "INFER_REQ";
            info.node_type = "INFER_REQ";

            npuPerfCounts.push_back(std::move(info));
        }
    }

    /// sanity check to avoid division by 0
    if (_npu_infer_stats_cnt == 0) {
        return {};
    }

    /// Add final statistics
    ov::ProfilingInfo info_avg = {
        ov::ProfilingInfo::Status::EXECUTED,
        std::chrono::microseconds(convertCCtoUS(_npu_infer_stats_accu_cc / _npu_infer_stats_cnt)),
        std::chrono::microseconds(convertCCtoUS(_npu_infer_stats_accu_cc / _npu_infer_stats_cnt)),
        "AVG",
        "AVG",
        "AVG",
        std::chrono::microseconds::zero()};
    npuPerfCounts.push_back(std::move(info_avg));
    ov::ProfilingInfo info_min = {ov::ProfilingInfo::Status::EXECUTED,
                                  std::chrono::microseconds(convertCCtoUS(_npu_infer_stats_min_cc)),
                                  std::chrono::microseconds(convertCCtoUS(_npu_infer_stats_min_cc)),
                                  "MIN",
                                  "MIN",
                                  "MIN",
                                  std::chrono::microseconds::zero()};
    npuPerfCounts.push_back(std::move(info_min));
    ov::ProfilingInfo info_max = {ov::ProfilingInfo::Status::EXECUTED,
                                  std::chrono::microseconds(convertCCtoUS(_npu_infer_stats_max_cc)),
                                  std::chrono::microseconds(convertCCtoUS(_npu_infer_stats_max_cc)),
                                  "MAX",
                                  "MAX",
                                  "MAX",
                                  std::chrono::microseconds::zero()};
    npuPerfCounts.push_back(std::move(info_max));
    return npuPerfCounts;
}

void NpuInferProfiling::sampleNpuTimestamps() {
    int64_t infer_duration_cc = static_cast<int64_t>(*(reinterpret_cast<uint64_t*>(npu_ts_infer_end)) -
                                                     *(reinterpret_cast<uint64_t*>(npu_ts_infer_start)));

    /// Update extremas
    if (infer_duration_cc < _npu_infer_stats_min_cc)
        _npu_infer_stats_min_cc = infer_duration_cc;
    if (infer_duration_cc > _npu_infer_stats_max_cc)
        _npu_infer_stats_max_cc = infer_duration_cc;
    _npu_infer_stats_accu_cc += infer_duration_cc;
    _npu_infer_stats_cnt++;
    /// only log individual infer durations if requested
    if (_loglevel >= ov::log::Level::WARNING) {
        _npu_infer_duration_log[_npu_infer_logidx++] = infer_duration_cc;
        if (_npu_infer_logidx >= _npu_infer_log_maxsize)
            _npu_infer_logidx = 0;
    }
}

int64_t NpuInferProfiling::convertCCtoUS(int64_t val_cc) const {
    OPENVINO_ASSERT(_dev_properties.timerResolution != 0,
                    "The device reports a timer resolution of zero, the durations cannot be converted to time");
    return (int64_t)(val_cc * 1000 * 1000 / _dev_properties.timerResolution);
}

NpuInferProfiling::~NpuInferProfiling() {
    /// deallocate npu_ts_infer_start and npu_ts_infer_end, allocated externally by ze driver
    try {
        auto context = static_cast<ze_context_handle_t>(_context->getHandle());
        if (context == nullptr) {
            return;
        }
        if (npu_ts_infer_start != nullptr) {
            const auto ze_ret = zeMemFree(context, npu_ts_infer_start);
            if (ZE_RESULT_SUCCESS != ze_ret) {
                report_release_failure("zeMemFree on npu_ts_infer_start", ze_ret);
            }
        }
        if (npu_ts_infer_end != nullptr) {
            const auto ze_ret = zeMemFree(context, npu_ts_infer_end);
            if (ZE_RESULT_SUCCESS != ze_ret) {
                report_release_failure("zeMemFree on npu_ts_infer_end", ze_ret);
            }
        }
    } catch (const std::exception& ex) {
        report_release_failure("Releasing the infer profiling buffers", ex.what());
    } catch (...) {
        report_release_failure("Releasing the infer profiling buffers", "unknown exception");
    }
}

}  // namespace zeroProfiling
}  // namespace intel_npu
