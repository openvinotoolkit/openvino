// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

#include "bytecode_builder.hpp"
#include "parameters.hpp"
#include "npu_bytecode_utils/instructions.hpp"
#include "utils/common.hpp"
#include "vm_runtime/virtual_machine.h"
#include "vm_value_helpers.hpp"

using namespace intel_npu::vm;
using namespace utils;

// NOLINTBEGIN(cppcoreguidelines-avoid-magic-numbers)

TEST_F(VirtualMachineInstructionTest, BufferCreateGetDim) {
    const auto i64 = getInt64Type();
    constexpr int16_t kElemI64TypeIndex = 0;

    auto function = BytecodeBuilder::FunctionBuilder(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME,
                                                     /*numGeneralRegisters=*/9,
                                                     /*paramTypes=*/{},
                                                     /*resultTypes=*/{i64, i64},
                                                     /*isEntrypoint=*/true)
                            .setImm(/*dst=*/1, /*imm=*/4)
                            .setImm(/*dst=*/2, /*imm=*/6)
                            .setImm(/*dst=*/3, /*imm=*/6)
                            .setImm(/*dst=*/4, /*imm=*/1)
                            .instruction(OpCode::BUFFER_CREATE, {/*dst=*/0, kElemI64TypeIndex, /*rank=*/2,
                                                                 /*shape=*/1, 2,
                                                                 /*strides=*/3, 4})
                            .setImm(/*dst=*/5, /*imm=*/0)
                            .setImm(/*dst=*/6, /*imm=*/1)
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/7, /*buffer=*/0, /*dim=*/5})
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/8, /*buffer=*/0, /*dim=*/6})
                            .retv({7, 8});

    const auto bytecode = BytecodeBuilder{}.addFunction(function).build();
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME), NPU_VM_SUCCESS);

    std::vector<npu_vm_value> args = {};
    std::vector<npu_vm_value> results = {intel_npu::vm::makeI64(0), intel_npu::vm::makeI64(0)};
    ASSERT_EQ(callWithResults(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME, args, results), NPU_VM_SUCCESS);

    EXPECT_EQ(results.at(0).i64, 4);
    EXPECT_EQ(results.at(1).i64, 6);
}

TEST_F(VirtualMachineInstructionTest, BufferSubviewMatchesRequestedSizes) {
    const auto i64 = getInt64Type();
    constexpr int16_t kElemI64TypeIndex = 0;

    auto function = BytecodeBuilder::FunctionBuilder(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME,
                                                     /*numGeneralRegisters=*/16,
                                                     /*paramTypes=*/{},
                                                     /*resultTypes=*/{i64, i64},
                                                     /*isEntrypoint=*/true)
                            .setImm(/*dst=*/1, /*imm=*/4)
                            .setImm(/*dst=*/2, /*imm=*/6)
                            .setImm(/*dst=*/3, /*imm=*/6)
                            .setImm(/*dst=*/4, /*imm=*/1)
                            .instruction(OpCode::BUFFER_CREATE, {/*dst=*/0, kElemI64TypeIndex, /*rank=*/2,
                                                                 /*shape=*/1, 2,
                                                                 /*strides=*/3, 4})
                            .setImm(/*dst=*/5, /*imm=*/1)
                            .setImm(/*dst=*/6, /*imm=*/1)
                            .setImm(/*dst=*/7, /*imm=*/2)
                            .setImm(/*dst=*/8, /*imm=*/3)
                            .setImm(/*dst=*/9, /*imm=*/1)
                            .setImm(/*dst=*/10, /*imm=*/1)
                            .instruction(OpCode::BUFFER_SUBVIEW, {/*dst=*/11, /*src=*/0, /*rank=*/2,
                                                                  /*offsets=*/5, 6,
                                                                  /*sizes=*/7, 8,
                                                                  /*strides=*/9, 10})
                            .setImm(/*dst=*/12, /*imm=*/0)
                            .setImm(/*dst=*/13, /*imm=*/1)
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/14, /*buffer=*/11, /*dim=*/12})
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/15, /*buffer=*/11, /*dim=*/13})
                            .retv({14, 15});

    const auto bytecode = BytecodeBuilder{}.addFunction(function).build();
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME), NPU_VM_SUCCESS);

    std::vector<npu_vm_value> args = {};
    std::vector<npu_vm_value> results = {intel_npu::vm::makeI64(0), intel_npu::vm::makeI64(0)};
    ASSERT_EQ(callWithResults(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME, args, results), NPU_VM_SUCCESS);

    EXPECT_EQ(results.at(0).i64, 2);
    EXPECT_EQ(results.at(1).i64, 3);
}

// Smoke test for buffer.store: build a function that allocates an owned i64 memref via buffer.create, stores a
// parameter value at static indices, and returns. Asserts the VM finalizes without halting. No buffer.load opcode
// exists yet, so the stored value cannot be read back; this exercises the executor's metadata lookup, bounds checking,
// permission check, and write path end-to-end through bytecode parsing and execution.
TEST_F(VirtualMachineInstructionTest, BufferStoreExecutes) {
    const auto i64 = getInt64Type();
    constexpr int16_t kElemI64TypeIndex = 0;
    constexpr int16_t kValueParamReg = 7;

    auto function = BytecodeBuilder::FunctionBuilder(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME,
                                                     /*numGeneralRegisters=*/8,
                                                     /*paramTypes=*/{i64},
                                                     /*resultTypes=*/{},
                                                     /*isEntrypoint=*/true)
                            .setImm(/*dst=*/1, /*imm=*/4)
                            .setImm(/*dst=*/2, /*imm=*/6)
                            .setImm(/*dst=*/3, /*imm=*/6)
                            .setImm(/*dst=*/4, /*imm=*/1)
                            .instruction(OpCode::BUFFER_CREATE, {/*dst=*/0, kElemI64TypeIndex, /*rank=*/2,
                                                                 /*shape=*/1, 2,
                                                                 /*strides=*/3, 4})
                            .setImm(/*dst=*/5, /*imm=*/1)
                            .setImm(/*dst=*/6, /*imm=*/2)
                            .instruction(OpCode::BUFFER_STORE, {/*buffer=*/0, /*value=*/kValueParamReg, /*rank=*/2,
                                                                /*indices=*/5, 6})
                            .ret();

    const auto bytecode = BytecodeBuilder{}.addFunction(function).build();
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME), NPU_VM_SUCCESS);

    std::vector<npu_vm_value> args = {intel_npu::vm::makeI64(static_cast<int64_t>(0x123456789ABCDEF))};
    std::vector<npu_vm_value> results = {};
    EXPECT_EQ(callWithResults(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME, args, results), NPU_VM_SUCCESS);
}

// Smoke test for buffer.store and buffer.load: build a function that allocates an owned i64 memref via buffer.create,
// stores a parameter value at static indices, reads it back, and returns it. This exercises the executor's metadata
// lookup, bounds checking, permission check, and both read/write paths end-to-end through bytecode parsing and
// execution
TEST_F(VirtualMachineInstructionTest, BufferStoreAndLoadRoundTripsValue) {
    const auto i64 = getInt64Type();
    constexpr int16_t kElemI64TypeIndex = 0;
    constexpr int16_t kValueParamReg = 9;
    constexpr int16_t kLoadedValueReg = 7;
    const auto storedValue = intel_npu::vm::makeI64(static_cast<int64_t>(0x123456789ABCDEF));

    auto function = BytecodeBuilder::FunctionBuilder(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME,
                                                     /*numGeneralRegisters=*/10,
                                                     /*paramTypes=*/{i64},
                                                     /*resultTypes=*/{i64},
                                                     /*isEntrypoint=*/true)
                            .setImm(/*dst=*/1, /*imm=*/1)
                            .setImm(/*dst=*/2, /*imm=*/1)
                            .setImm(/*dst=*/3, /*imm=*/1)
                            .setImm(/*dst=*/4, /*imm=*/1)
                            .setImm(/*dst=*/5, /*imm=*/0)
                            .setImm(/*dst=*/6, /*imm=*/0)
                            .instruction(OpCode::BUFFER_CREATE, {/*dst=*/0, kElemI64TypeIndex, /*rank=*/2,
                                                                 /*shape=*/1, 2,
                                                                 /*strides=*/3, 4})
                            .instruction(OpCode::BUFFER_STORE, {/*buffer=*/0, /*value=*/kValueParamReg, /*rank=*/2,
                                                                /*indices=*/5, 6})
                            .instruction(OpCode::BUFFER_LOAD, {/*dst=*/kLoadedValueReg, /*buffer=*/0, /*rank=*/2,
                                                               /*indices=*/5, 6})
                            .retv({kLoadedValueReg});

    const auto bytecode = BytecodeBuilder{}.addFunction(function).build();
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME), NPU_VM_SUCCESS);

    std::vector<npu_vm_value> args = {storedValue};
    std::vector<npu_vm_value> results = {intel_npu::vm::makeI64(0)};
    EXPECT_EQ(callWithResults(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME, args, results), NPU_VM_SUCCESS);

    EXPECT_EQ(results.at(0).i64, storedValue.i64);
}

// Build a buffer whose shape is supplied as i64 parameters at call time, then read each dimension back through
// buffer.get_dim. This exercises the runtime path for dynamically-shaped buffers: : the dim values stored in the buffer
// descriptor are whatever shape registers held at buffer.create time, and buffer.get_dim returns those runtime values.
TEST_F(VirtualMachineInstructionTest, BufferCreateGetDimDynamicShape) {
    const auto i64 = getInt64Type();
    constexpr int16_t kElemI64TypeIndex = 0;
    constexpr int16_t kDim0ParamReg = 10;
    constexpr int16_t kDim1ParamReg = 11;

    auto function = BytecodeBuilder::FunctionBuilder(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME,
                                                     /*numGeneralRegisters=*/12,
                                                     /*paramTypes=*/{i64, i64},
                                                     /*resultTypes=*/{i64, i64},
                                                     /*isEntrypoint=*/true)
                            .setImm(/*dst=*/2, /*imm=*/1)
                            .instruction(OpCode::BUFFER_CREATE, {/*dst=*/0, kElemI64TypeIndex, /*rank=*/2,
                                                                 /*shape=*/kDim0ParamReg, kDim1ParamReg,
                                                                 /*strides=*/kDim1ParamReg, 2})
                            .setImm(/*dst=*/3, /*imm=*/0)
                            .setImm(/*dst=*/4, /*imm=*/1)
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/5, /*buffer=*/0, /*dim=*/3})
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/6, /*buffer=*/0, /*dim=*/4})
                            .retv({5, 6});

    const auto bytecode = BytecodeBuilder{}.addFunction(function).build();
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME), NPU_VM_SUCCESS);

    std::vector<npu_vm_value> args = {intel_npu::vm::makeI64(7), intel_npu::vm::makeI64(11)};
    std::vector<npu_vm_value> results = {intel_npu::vm::makeI64(0), intel_npu::vm::makeI64(0)};
    ASSERT_EQ(callWithResults(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME, args, results), NPU_VM_SUCCESS);

    EXPECT_EQ(results.at(0).i64, 7);
    EXPECT_EQ(results.at(1).i64, 11);
}

// The source memref's dim 2 and the subview's dim-2 offset are both runtime values; sizes and strides are static.
// This builds a buffer.create with a parameter register in the dim-2 slot followed by a buffer.subview whose dim-2
// offset is the second parameter register. The view's dims must equal the requested sizes [1, 16, 31, 1280] regardless
// of the runtime input values.
TEST_F(VirtualMachineInstructionTest, BufferSubviewDynamicOffsetReturnsRequestedSizes) {
    const auto i64 = getInt64Type();
    constexpr int16_t kElemI64TypeIndex = 0;
    constexpr int16_t kDynSrcDim2ParamReg = 28;
    constexpr int16_t kDynOffsetParamReg = 29;

    auto function = BytecodeBuilder::FunctionBuilder(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME,
                                                     /*numGeneralRegisters=*/30,
                                                     /*paramTypes=*/{i64, i64},
                                                     /*resultTypes=*/{i64, i64, i64, i64},
                                                     /*isEntrypoint=*/true)
                            .setImm(/*dst=*/1, /*imm=*/1)
                            .setImm(/*dst=*/2, /*imm=*/16)
                            .setImm(/*dst=*/3, /*imm=*/1280)
                            .setImm(/*dst=*/4, /*imm=*/1)
                            .instruction(OpCode::BUFFER_CREATE, {/*dst=*/0, kElemI64TypeIndex, /*rank=*/4,
                                                                 /*shape=*/1, 2, kDynSrcDim2ParamReg, 3,
                                                                 /*strides=*/4, 4, 4, 4})
                            .setImm(/*dst=*/6, /*imm=*/0)
                            .setImm(/*dst=*/7, /*imm=*/0)
                            .setImm(/*dst=*/8, /*imm=*/0)
                            .setImm(/*dst=*/9, /*imm=*/1)
                            .setImm(/*dst=*/10, /*imm=*/16)
                            .setImm(/*dst=*/11, /*imm=*/31)
                            .setImm(/*dst=*/12, /*imm=*/1280)
                            .setImm(/*dst=*/13, /*imm=*/1)
                            .setImm(/*dst=*/14, /*imm=*/1)
                            .setImm(/*dst=*/15, /*imm=*/1)
                            .setImm(/*dst=*/16, /*imm=*/1)
                            .instruction(OpCode::BUFFER_SUBVIEW, {/*dst=*/5, /*src=*/0, /*rank=*/4,
                                                                  /*offsets=*/6, 7, kDynOffsetParamReg, 8,
                                                                  /*sizes=*/9, 10, 11, 12,
                                                                  /*strides=*/13, 14, 15, 16})
                            .setImm(/*dst=*/17, /*imm=*/0)
                            .setImm(/*dst=*/18, /*imm=*/1)
                            .setImm(/*dst=*/19, /*imm=*/2)
                            .setImm(/*dst=*/20, /*imm=*/3)
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/21, /*buffer=*/5, /*dim=*/17})
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/22, /*buffer=*/5, /*dim=*/18})
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/23, /*buffer=*/5, /*dim=*/19})
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/24, /*buffer=*/5, /*dim=*/20})
                            .retv({21, 22, 23, 24});

    const auto bytecode = BytecodeBuilder{}.addFunction(function).build();
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME), NPU_VM_SUCCESS);

    std::vector<npu_vm_value> args = {intel_npu::vm::makeI64(100), intel_npu::vm::makeI64(31)};
    std::vector<npu_vm_value> results = {intel_npu::vm::makeI64(0), intel_npu::vm::makeI64(0),
                                         intel_npu::vm::makeI64(0), intel_npu::vm::makeI64(0)};
    ASSERT_EQ(callWithResults(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME, args, results), NPU_VM_SUCCESS);

    EXPECT_EQ(results.at(0).i64, 1);
    EXPECT_EQ(results.at(1).i64, 16);
    EXPECT_EQ(results.at(2).i64, 31);
    EXPECT_EQ(results.at(3).i64, 1280);
}

// Verify that buffer.view creates a view with the exact shape and strides provided.
// Source is a flat 8-element i64 buffer reinterpreted as a 2x4 row-major view.
TEST_F(VirtualMachineInstructionTest, BufferViewMatchesRequestedShape) {
    const auto i64 = getInt64Type();
    constexpr int16_t kElemI64TypeIndex = 0;

    auto function = BytecodeBuilder::FunctionBuilder(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME,
                                                     /*numGeneralRegisters=*/13,
                                                     /*paramTypes=*/{},
                                                     /*resultTypes=*/{i64, i64},
                                                     /*isEntrypoint=*/true)
                            .setImm(/*dst=*/1, /*imm=*/8)
                            .setImm(/*dst=*/2, /*imm=*/1)
                            .instruction(OpCode::BUFFER_CREATE, {/*dst=*/0, kElemI64TypeIndex, /*rank=*/1,
                                                                 /*shape=*/1,
                                                                 /*strides=*/2})
                            .setImm(/*dst=*/3, /*imm=*/0)
                            .setImm(/*dst=*/4, /*imm=*/2)
                            .setImm(/*dst=*/5, /*imm=*/4)
                            .setImm(/*dst=*/6, /*imm=*/4)
                            .setImm(/*dst=*/7, /*imm=*/1)
                            .instruction(OpCode::BUFFER_VIEW,
                                         {/*dst=*/8, /*src=*/0, /*byteOffset=*/3, kElemI64TypeIndex, /*rank=*/2,
                                          /*shape=*/4, 5,
                                          /*strides=*/6, 7})
                            .setImm(/*dst=*/9, /*imm=*/0)
                            .setImm(/*dst=*/10, /*imm=*/1)
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/11, /*buffer=*/8, /*dim=*/9})
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/12, /*buffer=*/8, /*dim=*/10})
                            .retv({11, 12});

    const auto bytecode = BytecodeBuilder{}.addFunction(function).build();
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME), NPU_VM_SUCCESS);

    std::vector<npu_vm_value> args = {};
    std::vector<npu_vm_value> results = {intel_npu::vm::makeI64(0), intel_npu::vm::makeI64(0)};
    ASSERT_EQ(callWithResults(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME, args, results), NPU_VM_SUCCESS);

    EXPECT_EQ(results.at(0).i64, 2);
    EXPECT_EQ(results.at(1).i64, 4);
}

// Verify buffer.view with runtime-supplied shape registers: both shape dims are function parameters,
// exercising the dynamic-register path through the VM's buffer.view handler.
// Source is a flat 16-element i64 buffer; view shape {rows, cols} = {4, 4} is passed at call time.
TEST_F(VirtualMachineInstructionTest, BufferViewDynamicShapeMatchesRuntimeValues) {
    const auto i64 = getInt64Type();
    constexpr int16_t kElemI64TypeIndex = 0;
    constexpr int16_t kRowsParamReg = 12;
    constexpr int16_t kColsParamReg = 13;

    auto function = BytecodeBuilder::FunctionBuilder(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME,
                                                     /*numGeneralRegisters=*/14,
                                                     /*paramTypes=*/{i64, i64},
                                                     /*resultTypes=*/{i64, i64},
                                                     /*isEntrypoint=*/true)
                            .setImm(/*dst=*/1, /*imm=*/16)
                            .setImm(/*dst=*/2, /*imm=*/1)
                            .instruction(OpCode::BUFFER_CREATE, {/*dst=*/0, kElemI64TypeIndex, /*rank=*/1,
                                                                 /*shape=*/1,
                                                                 /*strides=*/2})
                            .setImm(/*dst=*/3, /*imm=*/0)
                            .setImm(/*dst=*/4, /*imm=*/1)
                            .instruction(OpCode::BUFFER_VIEW,
                                         {/*dst=*/5, /*src=*/0, /*byteOffset=*/3, kElemI64TypeIndex, /*rank=*/2,
                                          /*shape=*/kRowsParamReg, kColsParamReg,
                                          /*strides=*/kColsParamReg, 4})
                            .setImm(/*dst=*/6, /*imm=*/0)
                            .setImm(/*dst=*/7, /*imm=*/1)
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/8, /*buffer=*/5, /*dim=*/6})
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/9, /*buffer=*/5, /*dim=*/7})
                            .retv({8, 9});

    const auto bytecode = BytecodeBuilder{}.addFunction(function).build();
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME), NPU_VM_SUCCESS);

    std::vector<npu_vm_value> args = {intel_npu::vm::makeI64(4), intel_npu::vm::makeI64(4)};
    std::vector<npu_vm_value> results = {intel_npu::vm::makeI64(0), intel_npu::vm::makeI64(0)};
    ASSERT_EQ(callWithResults(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME, args, results), NPU_VM_SUCCESS);

    EXPECT_EQ(results.at(0).i64, 4);
    EXPECT_EQ(results.at(1).i64, 4);
}

TEST_F(VirtualMachineInstructionTest, BufferViewWithNonZeroByteOffset) {
    const auto i64 = getInt64Type();
    constexpr int16_t kElemI64TypeIndex = 0;

    auto function = BytecodeBuilder::FunctionBuilder(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME,
                                                     /*numGeneralRegisters=*/9,
                                                     /*paramTypes=*/{},
                                                     /*resultTypes=*/{i64},
                                                     /*isEntrypoint=*/true)
                            .setImm(/*dst=*/1, /*imm=*/4)
                            .setImm(/*dst=*/2, /*imm=*/1)
                            .instruction(OpCode::BUFFER_CREATE, {/*dst=*/0, kElemI64TypeIndex, /*rank=*/1,
                                                                 /*shape=*/1,
                                                                 /*strides=*/2})
                            // Byte offset 16 skips two i64 elements (2x8 bytes), leaving a 2-element view.
                            .setImm(/*dst=*/3, /*imm=*/16)
                            .setImm(/*dst=*/4, /*imm=*/2)
                            .setImm(/*dst=*/5, /*imm=*/1)
                            .instruction(OpCode::BUFFER_VIEW,
                                         {/*dst=*/6, /*src=*/0, /*byteOffset=*/3, kElemI64TypeIndex, /*rank=*/1,
                                          /*shape=*/4,
                                          /*strides=*/5})
                            .setImm(/*dst=*/7, /*imm=*/0)
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/8, /*buffer=*/6, /*dim=*/7})
                            .retv({8});

    const auto bytecode = BytecodeBuilder{}.addFunction(function).build();
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME), NPU_VM_SUCCESS);

    std::vector<npu_vm_value> args = {};
    std::vector<npu_vm_value> results = {intel_npu::vm::makeI64(0)};
    ASSERT_EQ(callWithResults(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME, args, results), NPU_VM_SUCCESS);

    EXPECT_EQ(results.at(0).i64, 2);
}

// Exercise the whole buffer instruction set against a single strided buffer in one function
TEST_F(VirtualMachineInstructionTest, BufferStoreLoadGetDimAndSubviewCompose) {
    const auto i64 = getInt64Type();
    constexpr int16_t kElemI64TypeIndex = 0;

    constexpr int16_t kBufReg = 0;
    constexpr int16_t kViewReg = 1;
    constexpr int16_t kDim0Reg = 2;
    constexpr int16_t kDim1Reg = 3;
    constexpr int16_t kStride0Reg = 4;
    constexpr int16_t kStride1Reg = 5;
    constexpr int16_t kOffset0Reg = 6;
    constexpr int16_t kOffset1Reg = 7;
    constexpr int16_t kSrcDimReg = 8;
    constexpr int16_t kViewDimReg = 9;
    constexpr int16_t kLoadedReg = 10;
    constexpr int16_t kStoredReg = 11;
    constexpr int16_t kLoadIdx0Reg = 12;
    constexpr int16_t kLoadIdx1Reg = 13;

    auto function = BytecodeBuilder::FunctionBuilder(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME,
                                                     /*numGeneralRegisters=*/14,
                                                     /*paramTypes=*/{},
                                                     /*resultTypes=*/{i64, i64, i64},
                                                     /*isEntrypoint=*/true)
                            .setImm(kDim0Reg, /*imm=*/2)
                            .setImm(kDim1Reg, /*imm=*/3)
                            .setImm(kStride0Reg, /*imm=*/3)
                            .setImm(kStride1Reg, /*imm=*/1)
                            .setImm(kOffset0Reg, /*imm=*/1)
                            .setImm(kOffset1Reg, /*imm=*/1)
                            .setImm(kStoredReg, /*imm=*/42)
                            .setImm(kLoadIdx0Reg, /*imm=*/1)
                            .setImm(kLoadIdx1Reg, /*imm=*/2)
                            // buf = int64_t[2][3], row-major strides (3, 1)
                            .instruction(OpCode::BUFFER_CREATE, {kBufReg, kElemI64TypeIndex, /*rank=*/2,
                                                                 /*shape=*/kDim0Reg, kDim1Reg,
                                                                 /*strides=*/kStride0Reg, kStride1Reg})
                            // buf[1][2] = 42
                            .instruction(OpCode::BUFFER_STORE, {kBufReg, /*value=*/kStoredReg, /*rank=*/2,
                                                                /*indices=*/kLoadIdx0Reg, kLoadIdx1Reg})
                            // loaded = buf[1][2] -> 42
                            .instruction(OpCode::BUFFER_LOAD, {/*dst=*/kLoadedReg, kBufReg, /*rank=*/2,
                                                               /*indices=*/kLoadIdx0Reg, kLoadIdx1Reg})
                            // srcDim = buf.shape[1] -> 3
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/kSrcDimReg, kBufReg, /*dim=*/kOffset1Reg})
                            // view = buf[1:2, 1:3] -> shape (1, 2)
                            .instruction(OpCode::BUFFER_SUBVIEW, {/*dst=*/kViewReg, /*src=*/kBufReg, /*rank=*/2,
                                                                  /*offsets=*/kOffset0Reg, kOffset1Reg,
                                                                  /*sizes=*/kOffset1Reg, kDim0Reg,
                                                                  /*strides=*/kOffset1Reg, kOffset1Reg})
                            // viewDim = view.shape[1] -> 2
                            .instruction(OpCode::BUFFER_GET_DIM, {/*dst=*/kViewDimReg, kViewReg, /*dim=*/kOffset1Reg})
                            .retv({kSrcDimReg, kViewDimReg, kLoadedReg});

    const auto bytecode = BytecodeBuilder{}.addFunction(function).build();
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME), NPU_VM_SUCCESS);

    std::vector<npu_vm_value> args = {};
    auto results = std::vector<npu_vm_value>(3, intel_npu::vm::makeI64(0));
    ASSERT_EQ(callWithResults(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME, args, results), NPU_VM_SUCCESS);

    // Source dim 1 of the 2x3 buffer
    EXPECT_EQ(results.at(0).i64, 3);
    // Subview dim 1 comes from the requested size, not the source
    EXPECT_EQ(results.at(1).i64, 2);
    // Value round-tripped through buffer.store / buffer.load
    EXPECT_EQ(results.at(2).i64, 42);
}

namespace {

constexpr int16_t kElemI64TypeIndex = 0;

// An i64 buffer type with unit strides, which are packed for rank 0 and rank 1
BufferType makeI64BufferType(BufferType::RankType rank, const std::vector<int64_t>& shape) {
    BufferType bufferType{};
    bufferType.dataTypeIndex = kElemI64TypeIndex;
    bufferType.rank = rank;
    bufferType.shape = shape;
    bufferType.strides = std::vector<int64_t>(shape.size(), 1);
    return bufferType;
}

// Builds bytecode from function, preceded by a helper that pins i64 to type index kElemI64TypeIndex
std::vector<uint8_t> buildWithI64AtTypeIndexZero(const BytecodeBuilder::FunctionBuilder& function,
                                                 const BytecodeBuilder::FunctionBuilder* second = nullptr) {
    auto elemTypeHolder = BytecodeBuilder::FunctionBuilder("elem_type_holder",
                                                           /*numGeneralRegisters=*/1,
                                                           /*paramTypes=*/{getInt64Type()},
                                                           /*resultTypes=*/{},
                                                           /*isEntrypoint=*/false)
                              .ret();
    BytecodeBuilder builder;
    builder.addFunction(elemTypeHolder).addFunction(function);
    if (second) {
        builder.addFunction(*second);
    }
    return builder.build();
}

// Builds bytecode whose function funcName takes one i64 buffer parameter of shape [numElements]. The function fills
// a new buffer of that shape with storedValue at index 0 and copies it into the parameter.
//
// buffer.copy accepts a copy only when the two buffer descriptors agree, element type included. A memref
// parameter's descriptor is built by extractMemRef rather than by an opcode, so it has to name its element type
// the same way buffer.create / buffer.view / buffer.from_const do. addFunction interns a function's parameter
// types, then its result types, then its function type, in the order functions are added, so the leading helper
// pins i64 to index 0 and leaves the function's BufferType at index 2. Naming the wrong one therefore fails
// the tests below instead of passing by coincidence.
std::vector<uint8_t> makeCopyIntoMemRefParameterBytecode(const char* funcName,
                                                         int64_t numElements,
                                                         int64_t storedValue) {
    constexpr int16_t kParamReg = 7;

    const auto bufferType = makeI64BufferType(/*rank=*/1, {numElements});

    auto function = BytecodeBuilder::FunctionBuilder(funcName,
                                                     /*numGeneralRegisters=*/8,
                                                     /*paramTypes=*/{Type{bufferType}},
                                                     /*resultTypes=*/{},
                                                     /*isEntrypoint=*/true)
                        .setImm(/*dst=*/1, /*imm=*/numElements)
                        .setImm(/*dst=*/2, /*imm=*/1)
                        .instruction(OpCode::BUFFER_CREATE,
                                     {/*dst=*/0,
                                      kElemI64TypeIndex,
                                      /*rank=*/1,
                                      /*shape=*/1,
                                      /*strides=*/2})
                        .setImm(/*dst=*/3, /*imm=*/storedValue)
                        .setImm(/*dst=*/4, /*imm=*/0)
                        .instruction(OpCode::BUFFER_STORE, {/*buffer=*/0, /*value=*/3, /*rank=*/1, /*indices=*/4})
                        .instruction(OpCode::BUFFER_COPY, {/*dst=*/kParamReg, /*src=*/0})
                        .ret();

    return buildWithI64AtTypeIndexZero(function);
}

// Builds bytecode whose entrypoint takes one i64 buffer parameter of the given rank and shape and only returns
std::vector<uint8_t> makeBufferParameterBytecode(BufferType::RankType rank, const std::vector<int64_t>& shape) {
    auto function = BytecodeBuilder::FunctionBuilder(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME,
                                                     /*numGeneralRegisters=*/1,
                                                     /*paramTypes=*/{Type{makeI64BufferType(rank, shape)}},
                                                     /*resultTypes=*/{},
                                                     /*isEntrypoint=*/true)
                        .ret();

    return buildWithI64AtTypeIndexZero(function);
}

// Runs the loaded main entrypoint with one rank-0 output memref over output and returns the inference status
npu_vm_result inferWithRankZeroOutput(npu_vm_engine* engine, int64_t& output) {
    npu_vm_runtime_mem_ref_handle_t outputMemRef = nullptr;
    if (npuVMRuntimeCreateMemRef(/*dimsCount=*/0, &outputMemRef) != NPU_VM_RUNTIME_RESULT_SUCCESS) {
        ADD_FAILURE() << "npuVMRuntimeCreateMemRef failed for a rank-0 memref";
        return NPU_VM_ERROR_UNKNOWN;
    }
    const MemRefGuard memRefGuard(outputMemRef);
    if (npuVMRuntimeSetMemRef(outputMemRef,
                              &output,
                              &output,
                              /*offset=*/0,
                              /*pSizes=*/nullptr,
                              /*pStrides=*/nullptr,
                              /*dimsCount=*/0) != NPU_VM_RUNTIME_RESULT_SUCCESS) {
        ADD_FAILURE() << "npuVMRuntimeSetMemRef failed for a rank-0 memref";
        return NPU_VM_ERROR_UNKNOWN;
    }

    npu_vm_runtime_execute_params2_t params{};
    params.pOutputs = &outputMemRef;
    params.numOfOutputs = 1;
    return npu_vm_infer2(engine, &params);
}

// Predicts the shape of one rank-0 output with the loaded output_shape function and returns the prediction status.
// On success, dimsCount receives the rank the output memref reads back with, through null sizes and strides as the
// plugin passes them for a rank-0 memref.
npu_vm_result predictRankZeroOutput(npu_vm_engine* engine, int64_t& dimsCount) {
    npu_vm_runtime_mem_ref_handle_t outputMemRef = nullptr;
    if (npuVMRuntimeCreateMemRef(/*dimsCount=*/0, &outputMemRef) != NPU_VM_RUNTIME_RESULT_SUCCESS) {
        ADD_FAILURE() << "npuVMRuntimeCreateMemRef failed for a rank-0 memref";
        return NPU_VM_ERROR_UNKNOWN;
    }
    const MemRefGuard memRefGuard(outputMemRef);

    npu_vm_runtime_predict_output_shape_params_t2 params{};
    params.pOutputs = &outputMemRef;
    params.numOfOutputs = 1;
    const auto status = npu_vm_predict_output_shape(engine, &params);
    if (status != NPU_VM_SUCCESS) {
        return status;
    }

    const void* basePtr = nullptr;
    const void* data = nullptr;
    int64_t offset = 0;
    EXPECT_EQ(npuVMRuntimeParseMemRef(outputMemRef,
                                      &basePtr,
                                      &data,
                                      &offset,
                                      /*pSizes=*/nullptr,
                                      /*pStrides=*/nullptr,
                                      &dimsCount),
              NPU_VM_RUNTIME_RESULT_SUCCESS);
    return status;
}

}  // namespace

TEST_F(VirtualMachineInstructionTest, BufferCopyIntoMemRefParameterMatchesBytecodeBuiltDescriptor) {
    constexpr int64_t kNumElements = 4;
    constexpr int64_t kStoredValue = 0x123456789ABCDEF;

    const auto bytecode =
        makeCopyIntoMemRefParameterBytecode(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME, kNumElements, kStoredValue);
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME), NPU_VM_SUCCESS);

    std::vector<int64_t> output(kNumElements, 0);
    std::vector<int64_t> sizes = {kNumElements};
    std::vector<int64_t> strides = {1};

    npu_vm_runtime_mem_ref_handle_t outputMemRef = nullptr;
    ASSERT_EQ(npuVMRuntimeCreateMemRef(/*dimsCount=*/1, &outputMemRef), NPU_VM_RUNTIME_RESULT_SUCCESS);
    // Destroy on scope exit so a failing assertion below does not leak the memref
    const MemRefGuard outputMemRefGuard(outputMemRef);
    ASSERT_EQ(npuVMRuntimeSetMemRef(outputMemRef, output.data(), output.data(), /*offset=*/0, sizes.data(),
                                    strides.data(), /*dimsCount=*/1),
              NPU_VM_RUNTIME_RESULT_SUCCESS);

    npu_vm_runtime_execute_params2_t params{};
    params.pOutputs = &outputMemRef;
    params.numOfOutputs = 1;

    EXPECT_EQ(npu_vm_infer2(engine, &params), NPU_VM_SUCCESS);
    EXPECT_EQ(output.at(0), kStoredValue);
}

struct RankZeroBinding {
    const char* name;
    std::vector<int64_t> shape;
    npu_vm_result expected;
};

class RankZeroBindingTest : public VirtualMachineInstructionTest, public testing::WithParamInterface<RankZeroBinding> {};

TEST_P(RankZeroBindingTest, OutputBinding) {
    const auto& param = GetParam();
    constexpr int64_t kStoredValue = 0x123456789ABCDEF;
    const bool writesOutput = !param.shape.empty() && param.shape.front() > 0;
    const auto bytecode = writesOutput ? makeCopyIntoMemRefParameterBytecode(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME,
                                                                            param.shape.front(),
                                                                            kStoredValue)
                                       : makeBufferParameterBytecode(static_cast<BufferType::RankType>(param.shape.size()),
                                                                     param.shape);
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME), NPU_VM_SUCCESS);

    int64_t output = 0;
    EXPECT_EQ(inferWithRankZeroOutput(engine, output), param.expected);
    EXPECT_EQ(output, writesOutput && param.expected == NPU_VM_SUCCESS ? kStoredValue : 0);
}

const RankZeroBinding rankZeroBindings[] = {
    {"OneElement", {1}, NPU_VM_SUCCESS},
    {"MultipleElements", {4}, NPU_VM_ERROR_INFERENCE_FAILED},
    {"Scalar", {}, NPU_VM_SUCCESS},
    {"DynamicVector", {-1}, NPU_VM_ERROR_INFERENCE_FAILED},
};

INSTANTIATE_TEST_SUITE_P(VirtualMachine,
                         RankZeroBindingTest,
                         testing::ValuesIn(rankZeroBindings),
                         [](const testing::TestParamInfo<RankZeroBinding>& info) { return info.param.name; });

class OutputShapePredictionTest : public VirtualMachineInstructionTest {
protected:
    void loadScalarPrediction(int64_t predictedSize) {
        const auto bytecode = makeCopyIntoMemRefParameterBytecode(NPU_VM_OUTPUT_SHAPE_PREDICTION_FUNCTION_NAME,
                                                                  1,
                                                                  predictedSize);
        ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_OUTPUT_SHAPE_PREDICTION_FUNCTION_NAME), NPU_VM_SUCCESS);
    }
};

// The compiler imports a rank-0 network output as a [1] buffer, so output_shape writes a one-entry shape [1] for it.
// Prediction accepts that and leaves the caller's rank-0 memref unchanged.
TEST_F(OutputShapePredictionTest, RankedOutputsFollowInputsAcrossLargeSmallLarge) {
    const Type shape{makeI64BufferType(1, {2})};
    auto makeCopy = [&](const char* name) {
        return BytecodeBuilder::FunctionBuilder(name, 4, {shape, shape, shape, shape}, {}, true)
            .instruction(OpCode::BUFFER_COPY, {2, 0})
            .instruction(OpCode::BUFFER_COPY, {3, 1})
            .ret();
    };
    auto prediction = makeCopy(NPU_VM_OUTPUT_SHAPE_PREDICTION_FUNCTION_NAME);
    auto inference = makeCopy(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME);
    const auto bytecode = buildWithI64AtTypeIndexZero(prediction, &inference);
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_OUTPUT_SHAPE_PREDICTION_FUNCTION_NAME), NPU_VM_SUCCESS);
    std::array<npu_vm_runtime_mem_ref, 4> refs{npu_vm_runtime_mem_ref(1), npu_vm_runtime_mem_ref(1),
                                               npu_vm_runtime_mem_ref(2), npu_vm_runtime_mem_ref(2)};
    std::array<npu_vm_runtime_mem_ref_handle_t, 4> handles{};
    for (size_t index = 0; index < handles.size(); ++index) {
        handles[index] = reinterpret_cast<npu_vm_runtime_mem_ref_handle_t>(&refs[index]);
    }
    npu_vm_runtime_predict_output_shape_params_t2 params{};
    params.pInputs = handles.data();
    params.numOfInputs = 2;
    params.pOutputs = handles.data() + 2;
    params.numOfOutputs = 2;
    int64_t length = 2;
    int64_t stride = 1;
    for (int64_t width : {64, 3, 64}) {
        int64_t dimensions[2][2] = {{2, width}, {width, 5}};
        for (size_t port = 0; port < 2; ++port) {
            auto* values = dimensions[port];
            ASSERT_EQ(npuVMRuntimeSetMemRef(handles[port], values, values, 0, &length, &stride, 1),
                      NPU_VM_RUNTIME_RESULT_SUCCESS);
        }
        ASSERT_EQ(npu_vm_predict_output_shape(engine, &params), NPU_VM_SUCCESS);
        EXPECT_EQ(refs[2].sizes, (std::vector<int64_t>{2, width}));
        EXPECT_EQ(refs[2].strides, (std::vector<int64_t>{width, 1}));
        EXPECT_EQ(refs[3].sizes, (std::vector<int64_t>{width, 5}));
        EXPECT_EQ(refs[3].strides, (std::vector<int64_t>{5, 1}));
        npu_vm_runtime_mem_ref first(1), second(1);
        npu_vm_runtime_mem_ref_handle_t outputs[] = {reinterpret_cast<npu_vm_runtime_mem_ref_handle_t>(&first),
                                                     reinterpret_cast<npu_vm_runtime_mem_ref_handle_t>(&second)};
        int64_t results[2][2]{};
        for (size_t port = 0; port < 2; ++port) {
            auto* values = results[port];
            ASSERT_EQ(npuVMRuntimeSetMemRef(outputs[port], values, values, 0, &length, &stride, 1),
                      NPU_VM_RUNTIME_RESULT_SUCCESS);
        }
        npu_vm_runtime_execute_params2_t execute{};
        execute.pInputs = handles.data();
        execute.pOutputs = outputs;
        execute.numOfInputs = execute.numOfOutputs = 2;
        ASSERT_EQ(npu_vm_infer2(engine, &execute), NPU_VM_SUCCESS);
        for (size_t port = 0; port < 2; ++port) {
            EXPECT_TRUE(std::equal(results[port], results[port] + 2, dimensions[port]));
        }
    }
}

TEST_F(OutputShapePredictionTest, MissingPredictionFunctionLeavesShapeUntouched) {
    const auto bytecode = makeCopyIntoMemRefParameterBytecode(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME, 1, 9);
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME), NPU_VM_SUCCESS);
    npu_vm_runtime_mem_ref output(1);
    output.sizes[0] = 17;
    auto handle = reinterpret_cast<npu_vm_runtime_mem_ref_handle_t>(&output);
    npu_vm_runtime_predict_output_shape_params_t2 params{};
    params.numOfOutputs = 1;
    params.pOutputs = &handle;
    EXPECT_EQ(npu_vm_predict_output_shape(engine, &params), NPU_VM_ERROR_OUTPUT_SHAPE_PREDICTION_FAILED);
    EXPECT_EQ(output.sizes[0], 17);
}

TEST_F(OutputShapePredictionTest, InvalidDescriptorsThenValidPredictionOnSameEngine) {
    ASSERT_NO_FATAL_FAILURE(loadScalarPrediction(7));
    npu_vm_runtime_mem_ref output(1);
    auto handle = reinterpret_cast<npu_vm_runtime_mem_ref_handle_t>(&output);
    npu_vm_runtime_predict_output_shape_params_t2 params{};
    params.pOutputs = &handle;
    EXPECT_EQ(npu_vm_predict_output_shape(engine, &params), NPU_VM_ERROR_OUTPUT_SHAPE_PREDICTION_FAILED);
    params.numOfOutputs = 1;
    params.pOutputs = nullptr;
    EXPECT_EQ(npu_vm_predict_output_shape(engine, &params), NPU_VM_ERROR_OUTPUT_SHAPE_PREDICTION_FAILED);
    params.pOutputs = &handle;
    handle = nullptr;
    EXPECT_EQ(npu_vm_predict_output_shape(engine, &params), NPU_VM_ERROR_OUTPUT_SHAPE_PREDICTION_FAILED);
    int64_t rank = -1;
    EXPECT_EQ(predictRankZeroOutput(engine, rank), NPU_VM_ERROR_OUTPUT_SHAPE_PREDICTION_FAILED);
    handle = reinterpret_cast<npu_vm_runtime_mem_ref_handle_t>(&output);
    ASSERT_EQ(npu_vm_predict_output_shape(engine, &params), NPU_VM_SUCCESS);
    EXPECT_EQ(output.sizes[0], 7);
    EXPECT_EQ(output.strides[0], 1);
}

TEST_F(OutputShapePredictionTest, PredictOutputShapeOfRankZeroOutputReadsOneEntryShape) {
    ASSERT_NO_FATAL_FAILURE(loadScalarPrediction(1));
    for (int run = 0; run < 2; ++run) {
        int64_t dimsCount = -1;
        ASSERT_EQ(predictRankZeroOutput(engine, dimsCount), NPU_VM_SUCCESS);
        EXPECT_EQ(dimsCount, 0) << run;
    }
}

// A rank-0 output holds one element, so any other predicted shape of its [1] buffer is an error.
TEST_F(OutputShapePredictionTest, PredictOutputShapeOfRankZeroOutputRejectsShapeOtherThanOne) {
    ASSERT_NO_FATAL_FAILURE(loadScalarPrediction(2));

    int64_t dimsCount = -1;
    EXPECT_EQ(predictRankZeroOutput(engine, dimsCount), NPU_VM_ERROR_OUTPUT_SHAPE_PREDICTION_FAILED);
}

// The plugin predicts every output in one call. A rank-0 output keeps rank 0, and the ranked output next to it gets
// its predicted size and packed stride.
TEST_F(OutputShapePredictionTest, PredictOutputShapeOfRankZeroAndRankedOutputsInOneCall) {
    constexpr int64_t kRankedOutputDim = 5;
    constexpr int16_t kRankZeroShapeReg = 8;
    constexpr int16_t kRankedShapeReg = 9;

    // Both outputs have rank-1 shape buffers: the rank-0 output is imported as [1], the ranked output has one dim
    const auto shapeBufferType = makeI64BufferType(/*rank=*/1, {1});
    auto function = BytecodeBuilder::FunctionBuilder(NPU_VM_OUTPUT_SHAPE_PREDICTION_FUNCTION_NAME,
                                                     /*numGeneralRegisters=*/10,
                                                     /*paramTypes=*/{Type{shapeBufferType}, Type{shapeBufferType}},
                                                     /*resultTypes=*/{},
                                                     /*isEntrypoint=*/true)
                        .setImm(/*dst=*/1, /*imm=*/1)
                        .setImm(/*dst=*/2, /*imm=*/1)
                        .instruction(OpCode::BUFFER_CREATE,
                                     {/*dst=*/0,
                                      kElemI64TypeIndex,
                                      /*rank=*/1,
                                      /*shape=*/1,
                                      /*strides=*/2})
                        .setImm(/*dst=*/3, /*imm=*/1)
                        .setImm(/*dst=*/4, /*imm=*/0)
                        .instruction(OpCode::BUFFER_STORE, {/*buffer=*/0, /*value=*/3, /*rank=*/1, /*indices=*/4})
                        .instruction(OpCode::BUFFER_COPY, {/*dst=*/kRankZeroShapeReg, /*src=*/0})
                        .setImm(/*dst=*/3, /*imm=*/kRankedOutputDim)
                        .instruction(OpCode::BUFFER_STORE, {/*buffer=*/0, /*value=*/3, /*rank=*/1, /*indices=*/4})
                        .instruction(OpCode::BUFFER_COPY, {/*dst=*/kRankedShapeReg, /*src=*/0})
                        .ret();
    const auto bytecode = buildWithI64AtTypeIndexZero(function);
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_OUTPUT_SHAPE_PREDICTION_FUNCTION_NAME), NPU_VM_SUCCESS);

    npu_vm_runtime_mem_ref_handle_t rankZeroMemRef = nullptr;
    npu_vm_runtime_mem_ref_handle_t rankedMemRef = nullptr;
    ASSERT_EQ(npuVMRuntimeCreateMemRef(/*dimsCount=*/0, &rankZeroMemRef), NPU_VM_RUNTIME_RESULT_SUCCESS);
    const MemRefGuard rankZeroGuard(rankZeroMemRef);
    ASSERT_EQ(npuVMRuntimeCreateMemRef(/*dimsCount=*/1, &rankedMemRef), NPU_VM_RUNTIME_RESULT_SUCCESS);
    const MemRefGuard rankedGuard(rankedMemRef);

    std::array<npu_vm_runtime_mem_ref_handle_t, 2> outputs = {rankZeroMemRef, rankedMemRef};
    npu_vm_runtime_predict_output_shape_params_t2 params{};
    params.pOutputs = outputs.data();
    params.numOfOutputs = static_cast<uint32_t>(outputs.size());
    ASSERT_EQ(npu_vm_predict_output_shape(engine, &params), NPU_VM_SUCCESS);

    const void* basePtr = nullptr;
    const void* data = nullptr;
    int64_t offset = 0;
    int64_t dimsCount = -1;
    ASSERT_EQ(npuVMRuntimeParseMemRef(rankZeroMemRef,
                                      &basePtr,
                                      &data,
                                      &offset,
                                      /*pSizes=*/nullptr,
                                      /*pStrides=*/nullptr,
                                      &dimsCount),
              NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(dimsCount, 0);

    int64_t size = 0;
    int64_t stride = 0;
    ASSERT_EQ(npuVMRuntimeParseMemRef(rankedMemRef, &basePtr, &data, &offset, &size, &stride, &dimsCount),
              NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(dimsCount, 1);
    EXPECT_EQ(size, kRankedOutputDim);
    EXPECT_EQ(stride, 1);
}

// The compiler imports a rank-0 network input as a [1] buffer too, so a rank-0 input memref is read as one element.
TEST_F(VirtualMachineInstructionTest, RankZeroInputMemRefBindsToOneElementBufferParameter) {
    constexpr int64_t kInputValue = 0x123456789ABCDEF;
    constexpr int16_t kInputReg = 0;
    constexpr int16_t kOutputReg = 1;

    const auto oneElementBufferType = makeI64BufferType(/*rank=*/1, {1});
    auto function =
        BytecodeBuilder::FunctionBuilder(NPU_VM_MAIN_INFERENCE_FUNCTION_NAME,
                                         /*numGeneralRegisters=*/2,
                                         /*paramTypes=*/{Type{oneElementBufferType}, Type{oneElementBufferType}},
                                         /*resultTypes=*/{},
                                         /*isEntrypoint=*/true)
            .instruction(OpCode::BUFFER_COPY, {/*dst=*/kOutputReg, /*src=*/kInputReg})
            .ret();
    const auto bytecode = buildWithI64AtTypeIndexZero(function);
    ASSERT_EQ(loadEntrypoint(bytecode, NPU_VM_MAIN_INFERENCE_FUNCTION_NAME), NPU_VM_SUCCESS);

    int64_t input = kInputValue;
    int64_t output = 0;
    std::array<int64_t, 1> outputSizes = {1};
    std::array<int64_t, 1> outputStrides = {1};

    npu_vm_runtime_mem_ref_handle_t inputMemRef = nullptr;
    npu_vm_runtime_mem_ref_handle_t outputMemRef = nullptr;
    ASSERT_EQ(npuVMRuntimeCreateMemRef(/*dimsCount=*/0, &inputMemRef), NPU_VM_RUNTIME_RESULT_SUCCESS);
    const MemRefGuard inputGuard(inputMemRef);
    ASSERT_EQ(npuVMRuntimeCreateMemRef(/*dimsCount=*/1, &outputMemRef), NPU_VM_RUNTIME_RESULT_SUCCESS);
    const MemRefGuard outputGuard(outputMemRef);
    ASSERT_EQ(npuVMRuntimeSetMemRef(inputMemRef,
                                    &input,
                                    &input,
                                    /*offset=*/0,
                                    /*pSizes=*/nullptr,
                                    /*pStrides=*/nullptr,
                                    /*dimsCount=*/0),
              NPU_VM_RUNTIME_RESULT_SUCCESS);
    ASSERT_EQ(npuVMRuntimeSetMemRef(outputMemRef,
                                    &output,
                                    &output,
                                    /*offset=*/0,
                                    outputSizes.data(),
                                    outputStrides.data(),
                                    /*dimsCount=*/1),
              NPU_VM_RUNTIME_RESULT_SUCCESS);

    npu_vm_runtime_execute_params2_t params{};
    params.pInputs = &inputMemRef;
    params.numOfInputs = 1;
    params.pOutputs = &outputMemRef;
    params.numOfOutputs = 1;

    EXPECT_EQ(npu_vm_infer2(engine, &params), NPU_VM_SUCCESS);
    EXPECT_EQ(output, kInputValue);
}

// NOLINTEND(cppcoreguidelines-avoid-magic-numbers)
