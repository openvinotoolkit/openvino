# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch
import openvino as ov

from pytorch_layer_test_class import PytorchLayerTest


class aten_sparse_mm(torch.nn.Module):
    def forward(self, lhs, rhs):
        return torch.sparse.mm(lhs.to_sparse(), rhs)


class aten_to_sparse_standalone(torch.nn.Module):
    def forward(self, x):
        return torch.ops.aten.to_sparse.default(x)


class aten_to_sparse_returned_with_sparse_mm(torch.nn.Module):
    def forward(self, lhs, rhs):
        sparse = torch.ops.aten.to_sparse.default(lhs)
        return torch.ops.aten._sparse_mm.default(sparse, rhs), sparse


class aten_sparse_sparse_mm(torch.nn.Module):
    def forward(self, lhs, rhs):
        return torch.sparse.mm(lhs.to_sparse(), rhs.to_sparse())


class aten_dense_sparse_mm(torch.nn.Module):
    def forward(self, lhs, rhs):
        return torch.ops.aten._sparse_mm.default(lhs, rhs)


class TestSparseMM(PytorchLayerTest):
    def _prepare_input(self, lhs, rhs):
        return (np.array(lhs, dtype=np.float32), np.array(rhs, dtype=np.float32))

    @pytest.mark.nightly
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize(
        "kwargs_to_prepare_input",
        [
            # Repro from openvinotoolkit/openvino#29685
            {
                "lhs": [[2.0, 0.0, 1.0], [0.0, 3.0, 0.0]],
                "rhs": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            },
            {
                "lhs": [[1.0, 2.0], [3.0, 4.0]],
                "rhs": [[5.0, 6.0], [7.0, 8.0]],
            },
            {
                "lhs": [[0.5, 0.0, 1.5, 2.0], [0.0, 1.0, 0.0, 3.0], [4.0, 0.0, 0.0, 1.0]],
                "rhs": [[1.0], [2.0], [3.0], [4.0]],
            },
        ],
    )
    def test_sparse_mm(self, kwargs_to_prepare_input, ie_device, precision, ir_version):
        if not PytorchLayerTest.use_torch_export():
            pytest.skip(
                "Dense torch.sparse.mm conversion targets torch.export graphs "
                "(aten.to_sparse + aten._sparse_mm). TorchScript sparse tensors are out of scope."
            )
        self._test(
            aten_sparse_mm(),
            ["aten::to_sparse", "aten::_sparse_mm"],
            ie_device,
            precision,
            ir_version,
            kwargs_to_prepare_input=kwargs_to_prepare_input,
            fx_kind=["aten.to_sparse", "aten._sparse_mm"],
        )

    def _skip_unless_torch_export(self):
        if not PytorchLayerTest.use_torch_export():
            pytest.skip(
                "Dense torch.sparse.mm conversion targets torch.export graphs "
                "(aten.to_sparse + aten._sparse_mm). TorchScript sparse tensors are out of scope."
            )

    @pytest.mark.nightly
    @pytest.mark.precommit_torch_export
    def test_standalone_to_sparse_fails_at_conversion(self, ie_device, precision, ir_version):
        # Returning lhs.to_sparse() must not become Parameter→Result; identity
        # conversion is only for to_sparse consumed by _sparse_mm.
        self._skip_unless_torch_export()
        example = (torch.ones(2, 3, dtype=torch.float32),)
        try:
            program = torch.export.export(aten_to_sparse_standalone(), example)
        except Exception as exc:
            pytest.skip(f"torch.export rejected standalone to_sparse: {exc}")
        with pytest.raises(ov.frontend.OpConversionFailure):
            ov.convert_model(program, dynamo=True)

    @pytest.mark.nightly
    @pytest.mark.precommit_torch_export
    def test_to_sparse_returned_with_sparse_mm_fails_at_conversion(self, ie_device, precision, ir_version):
        # A graph that both uses sparse.mm and returns the sparse tensor has a
        # to_sparse user that is not _sparse_mm (the graph output).
        self._skip_unless_torch_export()
        example = (
            torch.ones(2, 3, dtype=torch.float32),
            torch.ones(3, 2, dtype=torch.float32),
        )
        program = torch.export.export(aten_to_sparse_returned_with_sparse_mm(), example)
        with pytest.raises(ov.frontend.OpConversionFailure):
            ov.convert_model(program, dynamo=True)

    @pytest.mark.nightly
    @pytest.mark.precommit_torch_export
    def test_sparse_sparse_mm_fails_at_conversion(self, ie_device, precision, ir_version):
        # Both operands to_sparse(); sparse-sparse mm is outside the dense-RHS
        # dense-output pattern and must not become MatMul.
        self._skip_unless_torch_export()
        example = (
            torch.ones(2, 3, dtype=torch.float32),
            torch.ones(3, 2, dtype=torch.float32),
        )
        try:
            program = torch.export.export(aten_sparse_sparse_mm(), example)
        except Exception as exc:
            pytest.skip(f"torch.export rejected sparse-sparse mm: {exc}")
        with pytest.raises(ov.frontend.OpConversionFailure):
            ov.convert_model(program, dynamo=True)

    @pytest.mark.nightly
    @pytest.mark.precommit_torch_export
    def test_sparse_mm_skips_zeros_with_infinite_rhs(self, ie_device, precision, ir_version):
        # Sparse mm skips implicit zeros, so 0 * inf is not evaluated. Dense
        # MatMul would produce NaNs for this input.
        self._skip_unless_torch_export()
        lhs = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
        rhs = torch.tensor([[2.0], [float("inf")]], dtype=torch.float32)
        program = torch.export.export(aten_sparse_mm(), (lhs, rhs))
        converted = ov.convert_model(program, dynamo=True)
        result = ov.Core().compile_model(converted, ie_device)([lhs.numpy(), rhs.numpy()])[0]
        expected = torch.sparse.mm(lhs.to_sparse(), rhs).detach().numpy()
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.nightly
    @pytest.mark.precommit_torch_export
    def test_dense_sparse_mm_keeps_nan_for_zero_times_inf(self, ie_device, precision, ir_version):
        # PyTorch accepts two dense operands for aten::_sparse_mm and evaluates
        # 0 * Inf as NaN. Zero-skipping must not apply without to_sparse.
        self._skip_unless_torch_export()
        lhs = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
        rhs = torch.tensor([[2.0], [float("inf")]], dtype=torch.float32)
        try:
            program = torch.export.export(aten_dense_sparse_mm(), (lhs, rhs))
        except Exception as exc:
            pytest.skip(f"torch.export rejected dense _sparse_mm: {exc}")
        converted = ov.convert_model(program, dynamo=True)
        result = ov.Core().compile_model(converted, ie_device)([lhs.numpy(), rhs.numpy()])[0]
        expected = torch.ops.aten._sparse_mm.default(lhs, rhs).detach().numpy()
        np.testing.assert_array_equal(result, expected)
