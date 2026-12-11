# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Unit tests: the MP transformations (no device).
add_subdirectory(unit)

# The MP plugin end to end, its ranks on 2-4 devices of type OV_MP_TEST_DEVICE (GPU by default).
# The collective contract the rank devices meet is tested by the device plugins
# (src/tests/functional/plugin/shared/include/behavior/mp/).
if(ENABLE_FUNCTIONAL_TESTS)
    add_subdirectory(functional)
endif()

