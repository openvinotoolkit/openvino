// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "intel_npu/utils/zero/zero_types.hpp"

namespace intel_npu {

/**
 * @brief The tables of the level zero extension functions of a driver.
 * @details The components that call the extension functions get the tables from the driver and share them, so a table
 * stays valid for as long as one of them uses it.
 *
 * A table of an extension that the driver does not have is still returned, with the version 0 and no function
 * behind it, because callers decide by `version()` which features they can use. A function of such a table throws
 * when it is called, it never calls a null pointer. Only the table of an extension that was never created (a test that
 * did not fill it) makes a getter throw.
 */
class IDdiTables {
public:
    virtual std::shared_ptr<ze_graph_dditable_ext_curr_t> getGraph() const = 0;
    virtual std::shared_ptr<ze_command_queue_npu_dditable_ext_curr_t> getCommandQueue() const = 0;
    virtual std::shared_ptr<ze_graph_profiling_dditable_ext_curr_t> getProfiling() const = 0;
    virtual std::shared_ptr<ze_driver_npu_dditable_ext_curr_t> getDriver() const = 0;
    virtual std::shared_ptr<ze_context_npu_dditable_ext_curr_t> getContext() const = 0;

protected:
    virtual ~IDdiTables() = default;
};

}  // namespace intel_npu
