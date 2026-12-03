// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "../convert_common.hpp"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "openvino/op/matmul.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::intel_gpu::mlir {

struct ConvertMatMul {
    Operation* operator()(ConversionContext& context, const NodePtr& node) {
        auto loc = createLocation(context.context, node);
        auto& builder = context.builder();
        const auto inputs = context.getInputs(node);
        const auto elemType = node->get_output_element_type(0);
        const auto outPShape = node->get_output_partial_shape(0);
        auto origOutType = mlir::cast<RankedTensorType>(importTensor(context.context, outPShape, elemType));
        auto outDynDims = context.get_dynamic_dimension_values(outPShape);

        auto mmNode = std::dynamic_pointer_cast<ov::op::v0::MatMul>(node);
        assert(mmNode);
        bool trA = mmNode->get_transpose_a();
        bool trB = mmNode->get_transpose_b();
        assert(!(trA && trB) && "MatMul with both transpose_a and transpose_b is not supported");

        auto getShapeOFRs = [&](RankedTensorType type, ValueRange dynVals) -> SmallVector<OpFoldResult> {
            SmallVector<OpFoldResult> ofrs;
            size_t dynIdx = 0;
            for (int64_t d : type.getShape()) {
                if (ShapedType::isDynamic(d)) {
                    ofrs.push_back(dynVals[dynIdx++]);
                } else {
                    ofrs.push_back(builder.getIndexAttr(d));
                }
            }
            return ofrs;
        };

        auto getDimOFR = [&](Value v, int64_t idx) -> OpFoldResult {
            int64_t d = mlir::cast<RankedTensorType>(v.getType()).getDimSize(idx);
            if (!ShapedType::isDynamic(d)) {
                return builder.getIndexAttr(d);
            }
            Value cIdx = arith::ConstantIndexOp::create(builder, loc, idx);
            return tensor::DimOp::create(builder, loc, v, cIdx).getResult();
        };

        auto multiplyDims = [&](ArrayRef<OpFoldResult> ofrs, int64_t begin, int64_t end) -> std::pair<int64_t, Value> {
            int64_t staticProd = 1;
            Value dynProd = nullptr;
            for (int64_t i = begin; i < end; ++i) {
                if (auto attr = mlir::dyn_cast<Attribute>(ofrs[i])) {
                    staticProd *= mlir::cast<IntegerAttr>(attr).getInt();
                } else {
                    Value dv = mlir::cast<Value>(ofrs[i]);
                    dynProd = dynProd ? arith::MulIOp::create(builder, loc, dynProd, dv).getResult() : dv;
                }
            }
            if (!dynProd) {
                return {staticProd, nullptr};
            }
            if (staticProd != 1) {
                Value c = arith::ConstantIndexOp::create(builder, loc, staticProd);
                dynProd = arith::MulIOp::create(builder, loc, dynProd, c);
            }
            return {ShapedType::kDynamic, dynProd};
        };

        auto makeFill = [&](RankedTensorType type, ValueRange dynVals) -> Value {
            auto empty = tensor::EmptyOp::create(builder, loc, type, dynVals);
            auto zero = getConstant(builder, elemType, 0);
            return linalg::FillOp::create(builder, loc, mlir::ValueRange{zero}, mlir::ValueRange{empty}).getResult(0);
        };

        auto collapseLeadingTo2D = [&](Value v) -> Value {
            int64_t r = mlir::cast<RankedTensorType>(v.getType()).getRank();
            if (r <= 2) {
                return v;
            }
            SmallVector<ReassociationIndices> reassoc;
            ReassociationIndices lead;
            for (int64_t i = 0; i < r - 1; ++i) {
                lead.push_back(i);
            }
            reassoc.push_back(lead);
            reassoc.push_back(ReassociationIndices{r - 1});
            return tensor::CollapseShapeOp::create(builder, loc, v, reassoc).getResult();
        };

        const int64_t targetRank = origOutType.getRank();
        const auto outOFRs = getShapeOFRs(origOutType, outDynDims);
        SmallVector<Value, 2> ins{inputs[0], inputs[1]};

        // 1. Pure 2D MatMul.
        if (targetRank <= 2) {
            SmallVector<Value, 1> outs{makeFill(origOutType, outDynDims)};
            if (trA)
                return linalg::MatmulTransposeAOp::create(builder, loc, ins, outs);
            if (trB)
                return linalg::MatmulTransposeBOp::create(builder, loc, ins, outs);
            return linalg::MatmulOp::create(builder, loc, ins, outs);
        }

        auto tA = mlir::cast<RankedTensorType>(ins[0].getType());
        auto tB = mlir::cast<RankedTensorType>(ins[1].getType());

        auto allLeadingUnit = [](RankedTensorType t) {
            auto lead = t.getShape().drop_back(2);
            return std::all_of(lead.begin(), lead.end(), [](int64_t d) {
                return d == 1;
            });
        };

        // 2. Unit leading batch dims or ND x 2D (!trA): collapse directly to 2D MatMul.
        bool unitBatch = allLeadingUnit(tA) && allLeadingUnit(tB) && allLeadingUnit(origOutType);
        bool ndBy2d = (!trA && tB.getRank() == 2);
        if (unitBatch || ndBy2d) {
            ins[0] = collapseLeadingTo2D(ins[0]);
            ins[1] = collapseLeadingTo2D(ins[1]);

            auto [dim0Static, dim0Dyn] = multiplyDims(outOFRs, 0, targetRank - 1);
            int64_t dim1Static = origOutType.getDimSize(targetRank - 1);
            SmallVector<Value> fill2dDyn;
            if (dim0Dyn)
                fill2dDyn.push_back(dim0Dyn);
            if (ShapedType::isDynamic(dim1Static))
                fill2dDyn.push_back(mlir::cast<Value>(outOFRs[targetRank - 1]));

            auto out2dType = RankedTensorType::get({dim0Static, dim1Static}, origOutType.getElementType());
            SmallVector<Value, 1> outs{makeFill(out2dType, fill2dDyn)};

            Operation* mm = trA   ? linalg::MatmulTransposeAOp::create(builder, loc, ins, outs)
                            : trB ? linalg::MatmulTransposeBOp::create(builder, loc, ins, outs)
                                  : linalg::MatmulOp::create(builder, loc, ins, outs);

            SmallVector<ReassociationIndices> reassoc;
            ReassociationIndices lead;
            for (int64_t i = 0; i < targetRank - 1; ++i) {
                lead.push_back(i);
            }
            reassoc.push_back(lead);
            reassoc.push_back(ReassociationIndices{targetRank - 1});
            return tensor::ExpandShapeOp::create(builder, loc, origOutType, mm->getResult(0), reassoc, outOFRs).getOperation();
        }

        // 3. General 3D+ BatchMatMul: align rank and broadcast batch dims before collapsing to 3D.
        auto alignAndBroadcastBatch = [&](Value v) -> Value {
            auto t = mlir::cast<RankedTensorType>(v.getType());
            int64_t r = t.getRank();

            if (r < targetRank) {
                int64_t diff = targetRank - r;
                SmallVector<int64_t> expShape(diff, 1);
                SmallVector<OpFoldResult> expOFRs(diff, builder.getIndexAttr(1));
                for (int64_t i = 0; i < r; ++i) {
                    expShape.push_back(t.getDimSize(i));
                    expOFRs.push_back(getDimOFR(v, i));
                }
                SmallVector<ReassociationIndices> reassoc;
                ReassociationIndices first;
                for (int64_t i = 0; i <= diff; ++i) {
                    first.push_back(i);
                }
                reassoc.push_back(first);
                for (int64_t i = 1; i < r; ++i) {
                    reassoc.push_back(ReassociationIndices{diff + i});
                }

                auto expType = RankedTensorType::get(expShape, t.getElementType());
                v = tensor::ExpandShapeOp::create(builder, loc, expType, v, reassoc, expOFRs).getResult();
                t = expType;
            }

            SmallVector<int64_t> bcastAxes;
            for (int64_t i = 0; i < targetRank - 2; ++i) {
                if (t.getDimSize(i) == 1 && origOutType.getDimSize(i) != 1) {
                    bcastAxes.push_back(i);
                }
            }
            if (!bcastAxes.empty()) {
                SmallVector<int64_t> bcastShape;
                SmallVector<int64_t> reducedShape;
                SmallVector<Value> bcastDyn;
                SmallVector<OpFoldResult> sliceOffsets(targetRank, builder.getIndexAttr(0));
                SmallVector<OpFoldResult> sliceSizes;
                SmallVector<OpFoldResult> sliceStrides(targetRank, builder.getIndexAttr(1));

                for (int64_t i = 0; i < targetRank; ++i) {
                    bool isBcast = llvm::is_contained(bcastAxes, i);
                    sliceSizes.push_back(getDimOFR(v, i));
                    if (!isBcast) {
                        reducedShape.push_back(t.getDimSize(i));
                    }
                    int64_t dstD = isBcast ? origOutType.getDimSize(i) : t.getDimSize(i);
                    bcastShape.push_back(dstD);
                    if (ShapedType::isDynamic(dstD)) {
                        bcastDyn.push_back(isBcast ? mlir::cast<Value>(outOFRs[i]) : mlir::cast<Value>(getDimOFR(v, i)));
                    }
                }
                auto reducedType = RankedTensorType::get(reducedShape, t.getElementType());
                Value vReduced = tensor::ExtractSliceOp::create(builder, loc, reducedType, v, sliceOffsets, sliceSizes, sliceStrides).getResult();
                auto bcastType = RankedTensorType::get(bcastShape, t.getElementType());
                auto emp = tensor::EmptyOp::create(builder, loc, bcastType, bcastDyn);
                v = linalg::BroadcastOp::create(builder, loc, vReduced, emp, bcastAxes).getResult()[0];
            }

            if (targetRank > 3) {
                SmallVector<ReassociationIndices> reassoc;
                ReassociationIndices bIdx;
                for (int64_t i = 0; i <= targetRank - 3; ++i) {
                    bIdx.push_back(i);
                }
                reassoc.push_back(bIdx);
                reassoc.push_back(ReassociationIndices{targetRank - 2});
                reassoc.push_back(ReassociationIndices{targetRank - 1});
                v = tensor::CollapseShapeOp::create(builder, loc, v, reassoc).getResult();
            }
            return v;
        };

        ins[0] = alignAndBroadcastBatch(ins[0]);
        ins[1] = alignAndBroadcastBatch(ins[1]);

        auto [bStatic, bDyn] = multiplyDims(outOFRs, 0, targetRank - 2);
        int64_t mStatic = origOutType.getDimSize(targetRank - 2);
        int64_t nStatic = origOutType.getDimSize(targetRank - 1);
        SmallVector<Value> fill3dDyn;
        if (bDyn)
            fill3dDyn.push_back(bDyn);
        if (ShapedType::isDynamic(mStatic))
            fill3dDyn.push_back(mlir::cast<Value>(outOFRs[targetRank - 2]));
        if (ShapedType::isDynamic(nStatic))
            fill3dDyn.push_back(mlir::cast<Value>(outOFRs[targetRank - 1]));

        auto out3dType = RankedTensorType::get({bStatic, mStatic, nStatic}, origOutType.getElementType());
        SmallVector<Value, 1> outs{makeFill(out3dType, fill3dDyn)};

        Operation* mm = trA   ? linalg::BatchMatmulTransposeAOp::create(builder, loc, ins, outs)
                        : trB ? linalg::BatchMatmulTransposeBOp::create(builder, loc, ins, outs)
                              : linalg::BatchMatmulOp::create(builder, loc, ins, outs);

        if (targetRank > 3) {
            SmallVector<ReassociationIndices> reassoc;
            ReassociationIndices bIdx;
            for (int64_t i = 0; i <= targetRank - 3; ++i) {
                bIdx.push_back(i);
            }
            reassoc.push_back(bIdx);
            reassoc.push_back(ReassociationIndices{targetRank - 2});
            reassoc.push_back(ReassociationIndices{targetRank - 1});
            mm = tensor::ExpandShapeOp::create(builder, loc, origOutType, mm->getResult(0), reassoc, outOFRs).getOperation();
        }
        return mm;
    }
};

}  // namespace ov::intel_gpu::mlir