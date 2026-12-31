// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>

#include "common/pass/align_matmul_input_ranks.hpp"
#include "common/pass/convert_matmul_to_fc.hpp"
#include "common/pass/convert_tile_to_seq_tiles.hpp"
#include "common/pass/convert_to_leaky_relu.hpp"
#include "common/pass/convert_to_power_static.hpp"
#include "common/pass/convert_to_swish_cpu.hpp"
#include "common/pass/fc_bias_fusion.hpp"
#include "common/pass/move_readvalue_inputs_to_subgraph.hpp"
#include "common/pass/rnn_sequences_optimization.hpp"
#include "config.h"
#include "nodes/fullyconnected.h"
#include "nodes/gathermatmul.h"
#include "nodes/grouped_matmul.hpp"
#if defined(OPENVINO_ARCH_X86_64)
#    include "nodes/gated_residual.h"
#endif
#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/validate.hpp"
#include "ov_ops/fully_connected.hpp"
#include "transformations/common_optimizations/convert_tiled_moe_block_to_gather_matmuls.hpp"
#include "transformations/common_optimizations/move_fc_reshape_to_weights.hpp"
#include "transformations/common_optimizations/nop_elimination.hpp"
#include "transformations/common_optimizations/reshape_sequence_fusion.hpp"
#include "transformations/common_optimizations/transpose_to_reshape.hpp"
#include "transformations/convert_precision.hpp"
#include "transformations/defs.hpp"
#include "transformations/op_conversions/convert_fc_to_compressed.hpp"
#include "transformations/op_conversions/convert_fc_to_quantized_legacy.hpp"
#include "transformations/op_conversions/convert_gated_residual_to_compressed.hpp"
#include "transformations/op_conversions/convert_gather_matmul_to_compressed.hpp"
#include "transformations/op_conversions/convert_grouped_matmul_to_compressed.hpp"
#include "transformations/op_conversions/convert_grouped_matmul_to_gather_matmul.hpp"
#include "utils/precision_support.h"

#if defined(OPENVINO_ARCH_X86_64)
#    include "x64/pass/fp8_activation_quant_fc.hpp"
#endif

namespace ov::intel_cpu {

inline void ConvertToCPUSpecificOpset(std::shared_ptr<ov::Model>& model, const Config& config) {
    RUN_ON_FUNCTION_SCOPE(ConvertToCPUSpecificOpset);

    ov::pass::Manager manager("CPU:ConvertToCPUSpecificOpset");
    manager.set_per_pass_validation(false);

    // Convert public GroupedMatMul-17 into the internal GatherMatmul.
    // Must run before ConvertGatherMatmulToGatherMatmulCompressed, so that a lowered op still gets
    // its weights compressed (this is what the architectures without the native node rely on).
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::ConvertGroupedMatMulToGatherMatmul);
    // What the native GroupedMatMul node can execute stays out of the lowering; everything else (e.g.
    // non-constant weights, any op on non-x64) is still lowered to GatherMatmul.
    CPU_SET_CALLBACK_COMMON(
        manager,
        [](const std::shared_ptr<const ov::Node>& node) -> bool {
            std::string error_message;
            return ov::intel_cpu::node::GroupedMatMul::isSupportedOperation(node, error_message);
        },
        ov::pass::ConvertGroupedMatMulToGatherMatmul);

    // Fold the weights dequantization subgraph of the natively supported GroupedMatMul into
    // GroupedMatMulCompressed. The order relative to the lowering above doesn't matter on x64: the
    // callback already keeps the native ops out of the lowering, and the ops it still lowers have
    // non-constant weights, so they have nothing to compress.
    CPU_REGISTER_PASS_X64(manager,
                          ov::pass::ConvertGroupedMatMulToGroupedMatMulCompressed,
                          ov::intel_cpu::node::GroupedMatMul::getSupportedCompressedWeightsTypes(),
                          [&config](const std::shared_ptr<ov::op::internal::GroupedMatMulCompressed>& grouped_matmul,
                                    size_t IC,
                                    size_t OC,
                                    size_t group_size) {
                              return ov::intel_cpu::node::GroupedMatMul::isSupportedCompressedOperation(grouped_matmul,
                                                                                                        IC,
                                                                                                        OC,
                                                                                                        group_size,
                                                                                                        config);
                          });

    // TransformMoeBlockToGatherMatmuls
    CPU_REGISTER_PASS_X64(manager, ov::pass::ConvertTiledMoeBlockToGatherMatmuls);
    CPU_REGISTER_PASS_X64(manager, ov::pass::Validate);
    CPU_REGISTER_PASS_X64(manager,
                          ov::pass::ConvertGatherMatmulToGatherMatmulCompressed,
                          ov::intel_cpu::node::GatherMatmul::getSupportedCompressedActivationsTypes(),
                          ov::intel_cpu::node::GatherMatmul::getSupportedCompressedWeightsTypes(),
                          [&](const std::shared_ptr<ov::op::internal::GatherMatmulCompressed>& gather_matmul,
                              size_t IC,
                              size_t OC,
                              size_t group_size) {
                              return ov::intel_cpu::node::GatherMatmul::isSupportedCompressedOperation(gather_matmul,
                                                                                                       IC,
                                                                                                       OC,
                                                                                                       group_size,
                                                                                                       config);
                          });
    CPU_REGISTER_PASS_ARM64(manager, ov::pass::ConvertTiledMoeBlockToGatherMatmuls);
    CPU_REGISTER_PASS_ARM64(manager, ov::pass::Validate);
    CPU_REGISTER_PASS_ARM64(manager,
                            ov::pass::ConvertGatherMatmulToGatherMatmulCompressed,
                            ov::intel_cpu::node::GatherMatmul::getSupportedCompressedActivationsTypes(),
                            ov::intel_cpu::node::GatherMatmul::getSupportedCompressedWeightsTypes(),
                            [&](const std::shared_ptr<ov::op::internal::GatherMatmulCompressed>& gather_matmul,
                                size_t IC,
                                size_t OC,
                                size_t group_size) {
                                return ov::intel_cpu::node::GatherMatmul::isSupportedCompressedOperation(gather_matmul,
                                                                                                         IC,
                                                                                                         OC,
                                                                                                         group_size,
                                                                                                         config);
                            });

    CPU_REGISTER_PASS_COMMON(manager, ConvertMatMulToFC);
    CPU_REGISTER_PASS_COMMON(manager, FullyConnectedBiasFusion);

    CPU_REGISTER_PASS_COMMON(
        manager,
        pass::ConvertFullyConnectedToFullyConnectedCompressed,
        ov::intel_cpu::node::FullyConnected::getSupportedCompressedActivationsTypes(),
        ov::intel_cpu::node::FullyConnected::getSupportedCompressedWeightsTypes(),
        [&config](const std::shared_ptr<ov::op::internal::FullyConnected>& fc,
                  size_t IC,
                  size_t OC,
                  size_t group_size) {
            return ov::intel_cpu::node::FullyConnected::isSupportedCompressedOperation(fc, IC, OC, group_size, config);
        });

    CPU_REGISTER_PASS_X64(manager,
                          pass::ConvertGatedResidualToCompressed,
                          ov::intel_cpu::node::GatedResidual::getSupportedCompressedWeightsTypes(),
                          [](const std::shared_ptr<ov::op::internal::GatedResidual>& gated_residual) {
                              return ov::intel_cpu::node::GatedResidual::isSupportedCompressedOperation(gated_residual);
                          });

#if defined(OPENVINO_ARCH_X86_64)
    if (hasAvx2Support()) {
        CPU_REGISTER_PASS_X64(manager, pass::ConvertFCToFCQuantizedLegacy);
        CPU_REGISTER_PASS_COMMON(manager, ov::pass::MoveFCReshapeToWeights<ov::op::internal::FullyConnected>);
    }
#else
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::MoveFCReshapeToWeights<ov::op::internal::FullyConnected>);
#endif
#if defined(OPENVINO_ARCH_X86_64)
    // Native f8 x f8 FC: move the static fp8 activation quantization of the model (decomposed FakeConvert) into the
    // FC, which quantizes its src with the model scale, so the scalar FakeConvert chain is not executed. If a DQ group
    // size is given (by the user or by the model rt_info runtime_options), the model scales are dropped and the FC
    // quantizes its src at runtime (per token). Runs before ConvertToPowerStatic hides scalar Multiplies.
    if (hasFp8NativeMatmulSupport() && config.fcDynamicQuantizationGroupSize != 0) {
        const bool useStaticScale =
            !config.fcDynamicQuantizationGroupSizeSetExplicitly && !config.fcDynamicQuantizationGroupSizeFromRtInfo;
        CPU_REGISTER_PASS_COMMON(manager, Fp8ActivationQuantizationFC, useStaticScale);
    }
#endif
    CPU_REGISTER_PASS_COMMON(manager, AlignMatMulInputRanks);
    CPU_REGISTER_PASS_COMMON(manager, ConvertTileToSeqTiles);
    CPU_REGISTER_PASS_COMMON(manager, ConvertToPowerStatic);
    CPU_REGISTER_PASS_COMMON(manager, ConvertToLeakyRelu);
    CPU_REGISTER_PASS_COMMON(manager, ConvertToSwishCPU);
    CPU_REGISTER_PASS_COMMON(manager, OptimizeSequenceTransposes);
    // TransposeToReshape is also registered in MOC, but plugin-specific transformations
    // can introduce new Transpose nodes after MOC runs.
    CPU_REGISTER_PASS_COMMON(
        manager,
        ov::pass::TransposeToReshape);  // Should be after all transformations that can produce transposes
    CPU_REGISTER_PASS_COMMON(
        manager,
        ov::pass::ReshapeSequenceFusion);  // after transformation "MoveEltwiseUpThroughDataMov" there can be reshaped
                                           // sequences that should be eliminated or fused
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::ConstantFolding);
    CPU_REGISTER_PASS_COMMON(manager,
                             ov::pass::ConvertPrecision,
                             precisions_map{{ov::element::i64, ov::element::i32}},
                             type_to_fuse_map{{}},
                             false,
                             false);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::Validate);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::EliminateConvert);  // Need to clean up after the ConvertPrecision.
    CPU_REGISTER_PASS_COMMON(manager, MoveReadValueInputsToSubgraph);
    CPU_REGISTER_PASS_COMMON(manager, ov::pass::Validate);

    manager.run_passes(model);
}

}  // namespace ov::intel_cpu
