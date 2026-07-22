# Copyright (C) 2018-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

project(intel_cpu_thirdparty)

if(OV_COMPILER_IS_INTEL_LLVM AND WIN32)
    ov_add_compiler_flags("/Wno-microsoft-include")
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND MSVC_TOOLSET_VERSION GREATER_EQUAL 141)
    # Visual Studio 2017 (v141 toolset)
    # This flag is needed for enabling SIMD vectorization with command '#pragma omp simd'.
    # Compilation with '/openmp:experimental' key allow us to enable vectorizatikon capability in MSVC.
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /openmp:experimental")
endif()

if(ENABLE_LTO)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
endif()

function(ov_create_acl_version_file)
    set(ACL_ROOT_DIR "${intel_cpu_thirdparty_SOURCE_DIR}/ComputeLibrary")
    set(ACL_SCONSCRIPT_FILE_PATH "${ACL_ROOT_DIR}/SConscript")
    file(READ ${ACL_SCONSCRIPT_FILE_PATH} ACL_SCONSCRIPT_FILE_CONTENT)
    string(REGEX MATCH "v([0-9]+\\.[0-9]+\\.?[0-9]*)" ACL_VERSION "${ACL_SCONSCRIPT_FILE_CONTENT}")
    set(ACL_VERSION "${CMAKE_MATCH_1}")

    # Create version file in build subdirectory where oneDNN expects it (glob pattern */arm_compute_version.embed)
    file(MAKE_DIRECTORY "${ACL_ROOT_DIR}/build")
    set(ACL_VERSION_FILE_PATH "${ACL_ROOT_DIR}/build/arm_compute_version.embed")
    file(WRITE ${ACL_VERSION_FILE_PATH} "\"arm_compute_version=v${ACL_VERSION}\"")
endfunction()

function(ov_build_kleidiai_static)
    set(BUILD_SHARED_LIBS OFF)
    set(KLEIDIAI_BUILD_TESTS OFF CACHE BOOL "" FORCE)

    if(MSVC AND AARCH64)
        string(REPLACE "/D_ARM64_DISTINCT_NEON_TYPES" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
        string(REPLACE "/D_ARM64_DISTINCT_NEON_TYPES" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    endif()

    add_subdirectory(kleidiai EXCLUDE_FROM_ALL)
endfunction()

function(ov_add_onednn)
    set(CMAKE_COMPILE_WARNING_AS_ERROR OFF)
    set(CMAKE_DISABLE_FIND_PACKAGE_PythonInterp ON)
    set(DNNL_ENABLE_JIT_PROFILING ${BUILD_SHARED_LIBS} CACHE BOOL "" FORCE)
    if(BUILD_SHARED_LIBS AND ENABLE_PROFILING_ITT)
        set(DNNL_ENABLE_ITT_TASKS ON CACHE BOOL "" FORCE)
    else()
        set(DNNL_ENABLE_ITT_TASKS OFF CACHE BOOL "" FORCE)
    endif()
    set(DNNL_ENABLE_CONCURRENT_EXEC ON CACHE BOOL "" FORCE)
    set(DNNL_ENABLE_PRIMITIVE_CACHE ON CACHE BOOL "" FORCE) # Enable primitive cache for global sharing
    set(DNNL_ENABLE_MAX_CPU_ISA ON CACHE BOOL "" FORCE)
    set(DNNL_LIBRARY_TYPE "STATIC" CACHE STRING "" FORCE)
    set(DNNL_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(DNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if("${THREADING}" STREQUAL "TBB_ADAPTIVE")
        set(DNNL_CPU_RUNTIME "THREADPOOL" CACHE STRING "" FORCE)
    else()
        set(DNNL_CPU_RUNTIME "${THREADING}" CACHE STRING "" FORCE)
    endif()
    set(DNNL_GPU_RUNTIME "NONE" CACHE STRING "" FORCE)
    set(DNNL_BLAS_VENDOR "NONE" CACHE STRING "" FORCE)
    set(ONEDNN_ENABLE_GEMM_KERNELS_ISA "SSE41" CACHE STRING "" FORCE)
    # plugin does not use onednn graph
    set(ONEDNN_BUILD_GRAPH OFF CACHE BOOL "" FORCE)
    # select needed primitives
    set(DNNL_ENABLE_PRIMITIVE "CONVOLUTION;DECONVOLUTION;CONCAT;LRN;INNER_PRODUCT;MATMUL;POOLING;REDUCTION;REORDER;RNN;SOFTMAX" CACHE STRING "" FORCE)
    set(DNNL_ENABLE_WORKLOAD "INFERENCE" CACHE STRING "" FORCE)
    set(DNNL_LIBRARY_NAME "openvino_onednn_cpu" CACHE STRING "" FORCE)

    # Allow to enable oneDNN verbose with CPU_DEBUG_CAPS and rely on oneDNN default configuration otherwise
    if(ENABLE_CPU_DEBUG_CAPS)
        set(DNNL_VERBOSE ON CACHE STRING "" FORCE)
    endif()

    if(X86_64)
        set(DNNL_TARGET_ARCH "X64" CACHE STRING "" FORCE)
    elseif(X86)
        set(DNNL_TARGET_ARCH "X86" CACHE STRING "" FORCE)
    elseif(RISCV64)
        set(DNNL_TARGET_ARCH "RV64" CACHE STRING "" FORCE)
        include_directories(BEFORE "${intel_cpu_thirdparty_SOURCE_DIR}/xbyak_riscv")
    elseif(ARM)
        set(DNNL_TARGET_ARCH "ARM" CACHE STRING "" FORCE)
    elseif(AARCH64)
        set(DNNL_TARGET_ARCH "AARCH64" CACHE STRING "" FORCE)
    else()
        message(FATAL_ERROR "Unsupported system processor ${CMAKE_SYSTEM_PROCESSOR}")
    endif()

    if(AARCH64 OR ARM)
        set(DNNL_USE_ACL ON CACHE BOOL "Use ARM Compute Library kernels in oneDNN" FORCE)
    endif()

    set(SDL_cmake_included ON)  ## to skip internal SDL flags. SDL flags are already set on OV level
    if (ANDROID OR ((CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" OR OV_COMPILER_IS_CLANG) AND NOT (THREADING STREQUAL "OMP")))
        set(OpenMP_cmake_included ON) ## to skip "omp simd" inside a code. Lead to some crashes inside NDK LLVM..
    endif()

    # WA for old TBBConfig.cmake like tbb2019_20180718oss
    # they don't check that imported target is already created
    if(TBB_FOUND)
        set(TBB_cmake_included ON)
        set(DNNL_CPU_THREADING_RUNTIME "${THREADING}")
        function(find_package_tbb)
            # dummy
        endfunction()
        link_libraries(TBB::tbb)
    endif()

    if(CMAKE_COMPILER_IS_GNUCXX OR OV_COMPILER_IS_CLANG OR (OV_COMPILER_IS_INTEL_LLVM AND UNIX))
        ov_add_compiler_flags(-Wno-error)
        ov_add_compiler_flags(-Wno-undef)
        ov_add_compiler_flags(-Wno-missing-declarations)
        if(NOT CMAKE_COMPILER_IS_GNUCXX AND (ARM OR AARCH64))
            ov_add_compiler_flags(-Wno-macro-redefined)
        endif()
        if(CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 11 AND CMAKE_COMPILER_IS_GNUCXX)
            ov_add_compiler_flags(-Wno-array-bounds)
            ov_add_compiler_flags(-Wno-stringop-overflow)
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-overloaded-virtual")
            if(CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12)
                ov_add_compiler_flags(-Wno-restrict)
            endif()
        endif()
        if(OV_COMPILER_IS_INTEL_LLVM)
            ov_add_compiler_flags(-Wno-deprecated-this-capture)
            ov_add_compiler_flags(-Wno-deprecated-enum-enum-conversion)
        endif()
    endif()

    if(SUGGEST_OVERRIDE_SUPPORTED)
        # xbyak compilation fails
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-suggest-override")
    endif()

    # to find our FindACL.cmake
    if(DNNL_USE_ACL)
        list(APPEND CMAKE_MODULE_PATH "${intel_cpu_thirdparty_SOURCE_DIR}")
        # oneDNN needs arm_compute_version.embed file to detect ACL version
        # since the file has not been generated yet, it is created manually
        ov_create_acl_version_file()
    endif()

    # Workaround for ARM compiler flag conflicts: oneDNN sets -mcpu=generic which conflicts
    # with OpenVINO's -march=armv8.2-a+fp16 flags. Override oneDNN's arch optimization flags
    # to prevent the conflicting -mcpu=generic flag on ARM architectures.
    if(AARCH64 OR ARM)
        set(DNNL_ARCH_OPT_FLAGS "" CACHE STRING "Disable oneDNN's automatic -mcpu=generic to avoid conflicts with OpenVINO ARM flags" FORCE)
    endif()

    # oneDNN treats clang-cl as Clang in its MSVC generator path and adds
    # Unix-style frame-pointer flags (-fno-omit-frame-pointer and
    # -mno-omit-leaf-frame-pointer). clang-cl ignores these flags and reports
    # noisy -Wunknown-argument warnings, while oneDNN's MSVC branch avoids them.
    # Temporarily expose clang-cl as MSVC only while configuring oneDNN, then
    # restore the real compiler IDs immediately after add_subdirectory.
    if(OV_COMPILER_IS_CLANG_CL)
        set(OV_ONEDNN_C_COMPILER_ID ${CMAKE_C_COMPILER_ID})
        set(OV_ONEDNN_CXX_COMPILER_ID ${CMAKE_CXX_COMPILER_ID})
        set(CMAKE_C_COMPILER_ID MSVC)
        set(CMAKE_CXX_COMPILER_ID MSVC)
    endif()

    add_subdirectory(onednn EXCLUDE_FROM_ALL)

    if(DEFINED OV_ONEDNN_CXX_COMPILER_ID)
        set(CMAKE_C_COMPILER_ID ${OV_ONEDNN_C_COMPILER_ID})
        set(CMAKE_CXX_COMPILER_ID ${OV_ONEDNN_CXX_COMPILER_ID})
        unset(OV_ONEDNN_C_COMPILER_ID)
        unset(OV_ONEDNN_CXX_COMPILER_ID)
    endif()

    # Clear MASM source compile flags so assembler invocations do not inherit
    # /clang:... options or other C/C++ global flags. Collect MLAS ASM files
    # and explicitly remove per-source COMPILE_FLAGS.
    if(OV_COMPILER_IS_CLANG_CL)
        file(GLOB_RECURSE _mlas_asm_files
            "${CMAKE_CURRENT_SOURCE_DIR}/mlas/lib/amd64/*.asm"
        )
        if(_mlas_asm_files)
            set_source_files_properties(${_mlas_asm_files} PROPERTIES COMPILE_FLAGS "")
        endif()
    endif()

# 3rd-party code (Windows): don't fail the build on its warnings, but don't hide them either
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" OR (OV_COMPILER_IS_INTEL_LLVM AND WIN32) OR OV_COMPILER_IS_CLANG_CL)
        target_compile_options(dnnl PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:/WX->)
    endif()

    # install static libraries
    ov_install_static_lib(dnnl ${OV_CPACK_COMP_CORE})

    if(DNNL_USE_ACL AND NOT BUILD_SHARED_LIBS)
        # use ACLConfig.cmake in OpenVINOConfig.cmake in case of static build
        # we cannot use 'ov_install_static_lib' for imported targets,
        # but for this we need to install library files
        install(FILES $<TARGET_FILE:arm_compute::arm_compute>
                DESTINATION ${OV_CPACK_ARCHIVEDIR}
                COMPONENT ${OV_CPACK_COMP_CORE}
                ${OV_CPACK_COMP_CORE_EXCLUDE_ALL})
        install(FILES "${intel_cpu_thirdparty_SOURCE_DIR}/ACLConfig.cmake"
                DESTINATION ${OV_CPACK_OPENVINO_CMAKEDIR}
                COMPONENT ${OV_CPACK_COMP_CORE_DEV}
                ${OV_CPACK_COMP_CORE_DEV_EXCLUDE_ALL})
    endif()
endfunction()

if (ENABLE_SNIPPETS_LIBXSMM_TPP)
    # This flag is to suppress "warning as error" in libxsmm compilation, such as
    # "generator_common_aarch64.c:60:6: error: no previous declaration for ‘libxsmm_generator_vcvt_f32i8_aarch64_sve’ [-Werror=missing-declarations]"
    ov_add_compiler_flags(-Wno-missing-declarations)
    add_subdirectory(libxsmm EXCLUDE_FROM_ALL)
    ov_install_static_lib(libxsmm ${OV_CPACK_COMP_CORE})
endif()

if(ENABLE_MLAS_FOR_CPU)
    add_subdirectory(mlas EXCLUDE_FROM_ALL)

    # 3rd-party code (Windows): don't fail the build on its warnings, but don't hide them either
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" OR (OV_COMPILER_IS_INTEL_LLVM AND WIN32) OR OV_COMPILER_IS_CLANG_CL)
        target_compile_options(mlas PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:/WX->)
    endif()

    # Ensure MLAS C/C++ translation units are compiled with the required
    # ISA feature flags when using clang-cl on Windows. Use per-target
    # target_compile_options with language generator-expressions so these
    # /clang: flags apply only to C/C++ compile rules.
    if(OV_COMPILER_IS_CLANG_CL)
        target_compile_options(mlas PRIVATE
            $<$<COMPILE_LANGUAGE:C>:/clang:-msse4.1>
            $<$<COMPILE_LANGUAGE:CXX>:/clang:-msse4.1>
            $<$<COMPILE_LANGUAGE:C>:/clang:-mssse3>
            $<$<COMPILE_LANGUAGE:CXX>:/clang:-mssse3>
            $<$<COMPILE_LANGUAGE:C>:/clang:-mavx>
            $<$<COMPILE_LANGUAGE:CXX>:/clang:-mavx>
            $<$<COMPILE_LANGUAGE:C>:/clang:-mavx2>
            $<$<COMPILE_LANGUAGE:CXX>:/clang:-mavx2>
            $<$<COMPILE_LANGUAGE:C>:/clang:-mfma>
            $<$<COMPILE_LANGUAGE:CXX>:/clang:-mfma>
            $<$<COMPILE_LANGUAGE:C>:/clang:-mavx512f>
            $<$<COMPILE_LANGUAGE:CXX>:/clang:-mavx512f>
            $<$<COMPILE_LANGUAGE:C>:/clang:-mavx512bw>
            $<$<COMPILE_LANGUAGE:CXX>:/clang:-mavx512bw>
            $<$<COMPILE_LANGUAGE:C>:/clang:-mavx512dq>
            $<$<COMPILE_LANGUAGE:CXX>:/clang:-mavx512dq>
            $<$<COMPILE_LANGUAGE:C>:/clang:-mavx512vl>
            $<$<COMPILE_LANGUAGE:CXX>:/clang:-mavx512vl>
        )
    endif()
    ov_install_static_lib(mlas ${OV_CPACK_COMP_CORE})
endif()

if(ENABLE_KLEIDIAI_FOR_CPU)
    ov_build_kleidiai_static()
    ov_install_static_lib(kleidiai ${OV_CPACK_COMP_CORE})
endif()

if(RISCV64)
    set(XBYAK_RISCV_V ON)
    add_subdirectory(xbyak_riscv EXCLUDE_FROM_ALL)
    ov_install_static_lib(xbyak_riscv ${OV_CPACK_COMP_CORE})
endif()

ov_add_onednn()
