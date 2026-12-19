// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "zero_profiling.hpp"

#include <ze_graph_profiling_ext.h>

#include <algorithm>
#include <exception>

#include "intel_npu/config/options.hpp"
#include "intel_npu/profiling.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"
#include "zero_profiling.hpp"

namespace intel_npu {
namespace zeroProfiling {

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

bool ProfilingPool::create() {
    // To avoid  dynamic infer flow + perf_count_enabled calling static_cast<ze_graph_handle_t> which is not supported
    // in dynamic graph
    if (_graph->get_kind() == GraphKind::Dynamic) {
        return false;
    }

    // A driver without the profiling extension has no profiling, which the caller reports as unavailable
    if (_init_structs->getProfilingDdiTable().version() < ZE_PROFILING_DATA_EXT_VERSION_1_0) {
        return false;
    }

    auto ret = _init_structs->getProfilingDdiTable().pfnProfilingPoolCreate(
        static_cast<ze_graph_handle_t>(_graph->get_handle()),
        _profiling_count,
        &_handle);
    return ((ZE_RESULT_SUCCESS == ret) && (_handle != nullptr));
}

ProfilingPool::~ProfilingPool() {
    if (_handle && _init_structs->getContext()) {
        _init_structs->getProfilingDdiTable().pfnProfilingPoolDestroy(_handle);
    }
}

void ProfilingQuery::create(const std::shared_ptr<ProfilingPool>& profiling_pool) {
    _profiling_pool =
        profiling_pool;  // store profiling pool to make sure it is keeped alive until profiling query is destroyed
    THROW_ON_FAIL_FOR_LEVELZERO(
        "pfnProfilingQueryCreate",
        _init_structs->getProfilingDdiTable().pfnProfilingQueryCreate(_profiling_pool->_handle, _index, &_handle));
}

LayerStatistics ProfilingQuery::getLayerStatistics() const {
    verifyProfilingProperties();
    auto layerData = getData<ze_profiling_layer_info>();
    return profiling::convertLayersToIeProfilingInfo(layerData);
}

ProfilingQuery::~ProfilingQuery() {
    if (_handle && _init_structs->getContext()) {
        _init_structs->getProfilingDdiTable().pfnProfilingQueryDestroy(_handle);
    }
}

void ProfilingQuery::queryGetData(const ze_graph_profiling_type_t profilingType,
                                  uint32_t* pSize,
                                  uint8_t* pData) const {
    if (_handle && pSize) {
        THROW_ON_FAIL_FOR_LEVELZERO(
            "pfnProfilingQueryGetData",
            _init_structs->getProfilingDdiTable().pfnProfilingQueryGetData(_handle, profilingType, pSize, pData));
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
            _init_structs->getProfilingDdiTable().pfnDeviceGetProfilingDataProperties(_init_structs->getDevice(),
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
        auto log = Logger::global().clone("ZeroProfilingQuery");
        log.warning("Outdated NPU driver detected. Some features might not be available! "
                    "Profiling API version: plugin: %s, driver: %s",
                    stringifyVersion(currentProfilingVersion).c_str(),
                    stringifyVersion(profProp.extensionVersion).c_str());
    }
}

NpuInferStatistics NpuInferProfiling::getNpuInferStatistics() const {
    NpuInferStatistics npuPerfCounts;

    /// if the log isn't full/rolled over yet = skip reporting empty logs
    uint32_t stat_cnt = (_npu_infer_stats_cnt < _npu_infer_log_maxsize) ? _npu_infer_stats_cnt : _npu_infer_log_maxsize;
    if (stat_cnt != 0 && _loglevel >= ov::log::Level::DEBUG) {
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

NpuInferProfiling::NpuInferProfiling(const std::shared_ptr<ZeroInitStructsHolder>& init_structs,
                                     ov::log::Level loglevel,
                                     size_t command_list_count)
    : _init_structs(init_structs),
      _loglevel(loglevel),
      _logger("InferProfiling", loglevel),
      _command_list_count(command_list_count) {
    OPENVINO_ASSERT(_command_list_count > 0, "Inference profiling requires at least one command list");
    /// Fetch and store the device timer resolution
    _dev_properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
    THROW_ON_FAIL_FOR_LEVELZERO("zeDeviceGetProperties",
                                zeDeviceGetProperties(_init_structs->getDevice(), &_dev_properties));
    /// Request mem allocations
    ze_host_mem_alloc_desc_t desc = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
                                     nullptr,
                                     ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED};
    THROW_ON_FAIL_FOR_LEVELZERO("zeMemAllocHost",
                                zeMemAllocHost(_init_structs->getContext(),
                                               &desc,
                                               2 * _command_list_count * sizeof(uint64_t),
                                               64,
                                               &_timestamps));  // align to 64 bytes to match npu l2 cache line size
}

uint64_t* NpuInferProfiling::start_timestamp(size_t command_list_index) const {
    OPENVINO_ASSERT(command_list_index < _command_list_count, "Timestamp index is out of range");
    return static_cast<uint64_t*>(_timestamps) + 2 * command_list_index;
}

uint64_t* NpuInferProfiling::end_timestamp(size_t command_list_index) const {
    return start_timestamp(command_list_index) + 1;
}

int64_t NpuInferProfiling::timestampDelta(uint64_t from, uint64_t to) const {
    const uint32_t valid_bits = _dev_properties.timestampValidBits;
    if (valid_bits == 0 || valid_bits >= 64) {
        return static_cast<int64_t>(to - from);
    }

    // Timestamps wrap around after valid_bits, so interpret their difference modulo that range
    const uint64_t range = uint64_t{1} << valid_bits;
    const uint64_t delta = (to - from) & (range - 1);
    return delta >= range / 2 ? static_cast<int64_t>(delta) - static_cast<int64_t>(range) : static_cast<int64_t>(delta);
}

void NpuInferProfiling::sampleNpuTimestamps() {
    const uint64_t reference = *start_timestamp(0);
    int64_t first_start = 0;
    int64_t last_end = timestampDelta(reference, *end_timestamp(0));
    for (size_t i = 1; i < _command_list_count; i++) {
        first_start = std::min(first_start, timestampDelta(reference, *start_timestamp(i)));
        last_end = std::max(last_end, timestampDelta(reference, *end_timestamp(i)));
    }
    const int64_t infer_duration_cc = last_end - first_start;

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
    return (int64_t)(val_cc * 1000 * 1000 / _dev_properties.timerResolution);
}

NpuInferProfiling::~NpuInferProfiling() {
    if (_logger.isActive(ov::log::Level::INFO)) {
        try {
            for (const auto& info : getNpuInferStatistics()) {
                if (info.node_name == "AVG" || info.node_name == "MIN" || info.node_name == "MAX") {
                    const double latency_ms = static_cast<double>(info.real_time.count()) / 1000.0;
                    _logger.info("L0 latency %s: %.3f ms", info.node_name.c_str(), latency_ms);
                }
            }
        } catch (const std::exception& ex) {
            try {
                _logger.info("Failed to report L0 latency: %s", ex.what());
            } catch (...) {
            }
        } catch (...) {
            try {
                _logger.info("Failed to report L0 latency: unknown exception");
            } catch (...) {
            }
        }
    }

    auto context = _init_structs->getContext();
    if (context == nullptr || _timestamps == nullptr) {
        return;
    }
    auto ze_ret = zeMemFree(context, _timestamps);
    if (ZE_RESULT_SUCCESS != ze_ret) {
        _logger.error("zeMemFree on inference timestamps failed %#X", uint64_t(ze_ret));
    }
}

}  // namespace zeroProfiling
}  // namespace intel_npu
