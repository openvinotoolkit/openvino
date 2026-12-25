# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch
from packaging.version import parse as parse_version
import pytest

from pytorch_layer_test_class import PytorchLayerTest


class TestMaskedSelect(PytorchLayerTest):
    def _prepare_input(self, mask_select='ones', mask_dtype=bool, input_dtype=float):
        input_shape = [1, 10]
        mask = np.zeros(input_shape).astype(mask_dtype)
        if mask_select == 'ones':
            mask = np.ones(input_shape).astype(mask_dtype)
        if mask_select == 'random':
            idx = self.random.choice(10, 5)
            mask[:, idx] = 1
        return (self.random.randn(1, 10, dtype=input_dtype), mask)

    def create_model(self):
        import torch

        class aten_masked_select(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, mask):
                return x.masked_select(mask)


        return aten_masked_select(), "aten::masked_select"

    @pytest.mark.parametrize(
        "mask_select", ['zeros', 'ones', 'random'])
    @pytest.mark.parametrize("input_dtype", [np.float32, np.float64, int, np.int32])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_masked_select(self, mask_select, input_dtype, ie_device, precision, ir_version):
        self._test(*self.create_model(),
                   ie_device, precision, ir_version,
                   dynamic_shapes=False,
                   trace_model=True,
                   kwargs_to_prepare_input={'mask_select': mask_select, 'mask_dtype': bool, "input_dtype": input_dtype})

    @pytest.mark.skipif(parse_version(torch.__version__) >= parse_version("2.1.0"), reason="pytorch 2.1 and above does not support nonboolean mask")
    @pytest.mark.parametrize(
        "mask_select", ['zeros', 'ones', 'random'])
    @pytest.mark.parametrize("input_dtype", [np.float32, np.float64, int, np.int32])
    @pytest.mark.parametrize("mask_dtype", [np.uint8, np.int32, np.float32])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_masked_select_non_bool_mask(self, mask_select, mask_dtype, input_dtype, ie_device, precision, ir_version):
        self._test(*self.create_model(),
                   ie_device, precision, ir_version,
                   dynamic_shapes=False,
                   trace_model=True,
                   kwargs_to_prepare_input={'mask_select': mask_select, 'mask_dtype': mask_dtype, "input_dtype": input_dtype})


class TestMaskedSelectBroadcast(PytorchLayerTest):
    def _prepare_input(self, input_shape, mask_shape, input_dtype):
        return (self.random.randn(*input_shape, dtype=input_dtype), self.random.random_bool(*mask_shape))

    def create_model(self):
        class aten_masked_select(torch.nn.Module):
            def forward(self, x, mask):
                return x.masked_select(mask)

        return aten_masked_select(), "aten::masked_select"

    @pytest.mark.parametrize("input_shape,mask_shape", [
        ([3, 4], [4]),
        ([10, 10], [1, 10]),
        ([4, 10], [4, 1]),
        ([4], [2, 4]),
        ([4, 1], [1, 5]),
        ([2, 3, 4], [3, 1]),
        ([3, 4], []),
        ([], [3, 4]),
        ([], []),
        ([0, 4], [4]),
    ])
    @pytest.mark.parametrize("input_dtype", [np.float32, np.int32])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_masked_select_broadcast(self, input_shape, mask_shape, input_dtype, ie_device, precision, ir_version):
        self._test(*self.create_model(),
                   ie_device, precision, ir_version,
                   trace_model=True,
                   kwargs_to_prepare_input={'input_shape': input_shape, 'mask_shape': mask_shape,
                                            'input_dtype': input_dtype})

    @pytest.mark.parametrize("input_shape,mask_shape", [
        ([3, 4], [4]),
        ([4], [2, 4]),
        ([2, 3, 4], [3, 4]),
    ])
    @pytest.mark.precommit_torch_export
    def test_masked_select_broadcast_dynamic_export(self, input_shape, mask_shape, ie_device, precision, ir_version):
        self._test(*self.create_model(),
                   ie_device, precision, ir_version,
                   dynamic_shapes_for_export={"x": tuple(torch.export.Dim.DYNAMIC for _ in input_shape),
                                              "mask": tuple(torch.export.Dim.DYNAMIC for _ in mask_shape)},
                   kwargs_to_prepare_input={'input_shape': input_shape, 'mask_shape': mask_shape,
                                            'input_dtype': np.float32})
