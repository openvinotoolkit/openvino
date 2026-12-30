// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "bytecode_builder.hpp"
#include "npu_bytecode_utils/instructions.hpp"
#include "utils/common.hpp"
#include "vm_runtime/virtual_machine.h"
#include "vm_value_helpers.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using namespace intel_npu::vm;
using namespace utils;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers)

TEST_F(VirtualMachineInstructionTest, GetTilesFailsWithoutLoadParams) {
    const auto i64 = getInt64Type();
    auto function = BytecodeBuilder::FunctionBuilder(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME,
                                                     /*numGeneralRegisters=*/1,
                                                     /*paramTypes=*/{},
                                                     /*resultTypes=*/{i64},
                                                     /*isEntrypoint=*/true)
                            .instruction(OpCode::GET_DEVICE_TILE_COUNT, {/*dst=*/0})
                            .retv({0});

    const auto bytecode = BytecodeBuilder{}.addFunction(function).build();
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME), NPU_VM_SUCCESS);

    std::vector<npu_vm_value> args = {};
    std::vector<npu_vm_value> results = {intel_npu::vm::makeI64(0)};
    EXPECT_NE(callWithResults(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME, args, results), NPU_VM_SUCCESS);
}

TEST_F(VirtualMachineInstructionTest, GetTilesReturnsDeviceTileCountFromLoadParams) {
    const auto i64 = getInt64Type();
    auto function = BytecodeBuilder::FunctionBuilder(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME,
                                                     /*numGeneralRegisters=*/1,
                                                     /*paramTypes=*/{},
                                                     /*resultTypes=*/{i64},
                                                     /*isEntrypoint=*/true)
                            .instruction(OpCode::GET_DEVICE_TILE_COUNT, {/*dst=*/0})
                            .retv({0});

    const auto bytecode = BytecodeBuilder{}.addFunction(function).build();
    ASSERT_EQ(npu_vm_parse_module(bytecode.data(), static_cast<uint32_t>(bytecode.size()), &module), NPU_VM_SUCCESS);
    ASSERT_EQ(npu_vm_get_function_info(module, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME, &funcInfo), NPU_VM_SUCCESS);
    ASSERT_EQ(npu_vm_new_engine(&engine), NPU_VM_SUCCESS);

    npu_vm_module_load_params loadParams{};
    loadParams.concurrentJobCount = 1;
    loadParams.tileCount = 4;
    ASSERT_EQ(npu_vm_load_module(engine, &loadParams, module), NPU_VM_SUCCESS);

    std::vector<npu_vm_value> args = {};
    std::vector<npu_vm_value> results = {intel_npu::vm::makeI64(0)};
    ASSERT_EQ(callWithResults(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME, args, results), NPU_VM_SUCCESS);

    EXPECT_EQ(results.at(0).i64, 4);
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers)
