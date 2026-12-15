# Copyright (C) 2018-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

if(NOT ARM_COMPUTE_INCLUDE_DIR AND NOT ARM_COMPUTE_LIB_DIR AND NOT TARGET arm_compute::arm_compute)
	include(${OpenVINO_SOURCE_DIR}/thirdparty/patches.cmake)
	ov_apply_patch(PATCH "${CMAKE_CURRENT_LIST_DIR}/acl-reduce-nan.patch"
				   WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/ComputeLibrary")
	set_property(GLOBAL PROPERTY OV_ACL_NAN_SAFE_REDUCE ON)
endif()

include(${CMAKE_CURRENT_LIST_DIR}/ACLConfig.cmake)
