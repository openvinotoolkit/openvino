// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <level_zero/ze_api.h>
#include <ze_graph_ext.h>
#include <ze_graph_profiling_ext.h>

#include <chrono>
#include <climits>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/icontext.hpp"
#include "intel_npu/utils/zero/idevice.hpp"
#include "intel_npu/utils/zero/iext_tables.hpp"
#include "intel_npu/utils/zero/zero_types.hpp"
#include "openvino/runtime/profiling_info.hpp"

namespace intel_npu {
namespace zeroProfiling {

constexpr uint32_t POOL_SIZE = 1;

struct ProfilingPool {
    // The pool is made on the graph with the given handle, it needs only the profiling table of the driver. The graph
    // must outlive the pool.
    ProfilingPool(const std::shared_ptr<IContext>& context,
                  const std::shared_ptr<ze_graph_profiling_dditable_ext_curr_t>& profiling_ext,
                  void* graph_handle,
                  uint32_t profiling_count);
    ProfilingPool(const ProfilingPool&) = delete;
    ProfilingPool& operator=(const ProfilingPool&) = delete;
    bool create();

    ~ProfilingPool();

    // The context is kept to outlive the pool created on it
    std::shared_ptr<IContext> _context;
    std::shared_ptr<ze_graph_profiling_dditable_ext_curr_t> _profiling_ext;
    const ze_graph_handle_t _graph_handle;
    const uint32_t _profiling_count;

    ze_graph_profiling_pool_handle_t _handle = nullptr;
};

struct ProfilingQuery {
    ProfilingQuery(const std::shared_ptr<IContext>& context, const std::shared_ptr<IDevice>& device, uint32_t index);
    ProfilingQuery(const ProfilingQuery&) = delete;
    ProfilingQuery& operator=(const ProfilingQuery&) = delete;
    void create(const std::shared_ptr<ProfilingPool>& profiling_pool);
    void* getHandle() const {
        return _handle;
    }
    // The layers of the profiling data, after the profiling version of the driver was checked
    std::vector<ze_profiling_layer_info> getLayerInfo() const;
    template <class ProfilingData>
    std::vector<ProfilingData> getData() const;
    ~ProfilingQuery();

private:
    void queryGetData(const ze_graph_profiling_type_t profilingType, uint32_t* pSize, uint8_t* pData) const;
    void getProfilingProperties(ze_device_profiling_data_properties_t* properties) const;
    void verifyProfilingProperties() const;

    // The context and the device are kept to outlive the query created on them
    std::shared_ptr<IContext> _context;
    std::shared_ptr<IDevice> _device;
    std::shared_ptr<ze_graph_profiling_dditable_ext_curr_t> _profiling_ext;
    const uint32_t _index;

    std::shared_ptr<ProfilingPool> _profiling_pool = nullptr;

    ze_graph_profiling_query_handle_t _handle = nullptr;
};

extern template std::vector<uint8_t> ProfilingQuery::getData<uint8_t>() const;

struct NpuInferProfiling final {
    NpuInferProfiling(const std::shared_ptr<IContext>& context,
                      const std::shared_ptr<IDevice>& device,
                      ov::log::Level loglevel);
    NpuInferProfiling(const NpuInferProfiling&) = delete;
    NpuInferProfiling& operator=(const NpuInferProfiling&) = delete;
    NpuInferProfiling(NpuInferProfiling&&) = delete;
    NpuInferProfiling& operator=(NpuInferProfiling&&) = delete;

    void sampleNpuTimestamps();
    std::vector<ov::ProfilingInfo> getNpuInferStatistics() const;

    ~NpuInferProfiling();

    /// Buffers allocated by ZE driver
    void* npu_ts_infer_start = 0;
    void* npu_ts_infer_end = 0;

private:
    // The context is kept to outlive the buffers allocated on it
    std::shared_ptr<IContext> _context;
    ov::log::Level _loglevel;
    Logger _logger;
    ze_device_properties_t _dev_properties = {};
    int64_t _npu_infer_stats_min_cc = LLONG_MAX;
    int64_t _npu_infer_stats_max_cc = 0;
    int64_t _npu_infer_stats_accu_cc = 0;
    uint32_t _npu_infer_stats_cnt = 0;
    uint32_t _npu_infer_logidx = 0;
    static const uint32_t _npu_infer_log_maxsize = 1024;
    /// rolling buffer to store duration of last <_npu_infer_log_maxsize number> infers
    int64_t _npu_infer_duration_log[_npu_infer_log_maxsize];

    /// Helper function to convert npu clockcycles to usec
    int64_t convertCCtoUS(int64_t val_cc) const;
};

}  // namespace zeroProfiling
}  // namespace intel_npu
