# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Unit tests: the MP transformations (no device).
add_subdirectory(unit)

# Functional tests: the MP plugin end to end, its ranks on 2-4 mock rank devices,
# which run on the reference interpreter of the TEMPLATE plugin and import from IR.
if(ENABLE_TEMPLATE AND ENABLE_OV_IR_FRONTEND)
    add_subdirectory(mock_device)
    add_subdirectory(functional)
endif()

