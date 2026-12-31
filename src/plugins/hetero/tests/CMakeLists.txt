# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

add_subdirectory(unit)
if(ENABLE_FUNCTIONAL_TESTS)
    add_subdirectory(functional)
endif()
