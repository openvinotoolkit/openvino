// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "intel_npu/utils/zero/iddi_tables.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_types.hpp"

namespace intel_npu {

/**
 * @brief The level zero extension tables of the driver, filled by ZeroDriver.
 * @details ZeroDriver creates and fills it while it negotiates the extensions. The components that call the extension
 * functions share the tables, as a whole or each table on its own, so a table stays valid for as long as one of them
 * uses it, and a test can fill them with its own tables. A table of an extension that was not negotiated has the
 * version 0, see IDdiTables. Each table made by makeTable() keeps the level zero loader loaded, so it stays valid
 * even if only that table is kept.
 */
class ZeroDdiTables final : public IDdiTables {
public:
    /**
     * @param zeroApi The owner of the level zero loader. The tables point into the driver library, which the loader
     * loads, so holding it keeps the loader, and with it the driver library, loaded for as long as the tables are used.
     * ZeroDriver always gives it. It is null only for tables that are not backed by a driver, such as the stub tables
     * of a test, which then need no loader.
     */
    explicit ZeroDdiTables(std::shared_ptr<ZeroApi> zeroApi = nullptr) : _zero_api(std::move(zeroApi)) {}

    /**
     * @brief Creates a table that keeps the level zero loader loaded for as long as the table lives.
     * @details A table points into the driver library, so a component that keeps only one table, and not these
     * tables or the driver, must still keep the library loaded. The driver makes every table through this.
     */
    template <class Table, class... Args>
    std::shared_ptr<Table> makeTable(Args&&... args) const {
        return std::shared_ptr<Table>(new Table(std::forward<Args>(args)...), [zeroApi = _zero_api](Table* table) {
            delete table;
            // used after the delete, so the loader outlives the table, and the capture is not unused
            static_cast<void>(zeroApi);
        });
    }

    std::shared_ptr<ze_graph_dditable_ext_curr_t> graph;
    std::shared_ptr<ze_command_queue_npu_dditable_ext_curr_t> commandQueue;
    std::shared_ptr<ze_graph_profiling_dditable_ext_curr_t> profiling;
    std::shared_ptr<ze_driver_npu_dditable_ext_curr_t> driver;
    std::shared_ptr<ze_context_npu_dditable_ext_curr_t> context;

    std::shared_ptr<ze_graph_dditable_ext_curr_t> getGraph() const override {
        OPENVINO_ASSERT(graph != nullptr, "The graph extension table is not available");
        return graph;
    }
    std::shared_ptr<ze_command_queue_npu_dditable_ext_curr_t> getCommandQueue() const override {
        OPENVINO_ASSERT(commandQueue != nullptr, "The command queue extension table is not available");
        return commandQueue;
    }
    std::shared_ptr<ze_graph_profiling_dditable_ext_curr_t> getProfiling() const override {
        OPENVINO_ASSERT(profiling != nullptr, "The profiling extension table is not available");
        return profiling;
    }
    std::shared_ptr<ze_driver_npu_dditable_ext_curr_t> getDriver() const override {
        OPENVINO_ASSERT(driver != nullptr, "The driver extension table is not available");
        return driver;
    }
    std::shared_ptr<ze_context_npu_dditable_ext_curr_t> getContext() const override {
        OPENVINO_ASSERT(context != nullptr, "The context extension table is not available");
        return context;
    }

private:
    std::shared_ptr<ZeroApi> _zero_api;
};

}  // namespace intel_npu
