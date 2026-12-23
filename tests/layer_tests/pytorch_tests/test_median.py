# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class aten_median(torch.nn.Module):
    def __init__(self, op, dim, keepdim):
        super().__init__()
        self.op = getattr(torch, op)
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x):
        if self.dim is None:
            return self.op(x)
        if self.keepdim is None:
            return self.op(x, self.dim)
        return self.op(x, self.dim, self.keepdim)


class TestMedian(PytorchLayerTest):
    def _prepare_input(self, shape, dtype, with_nan):
        # unique values, so the returned indices are well defined
        data = np.arange(np.prod(shape)).astype(dtype)
        self.random.shuffle(data)
        data = data.reshape(shape)
        if with_nan:
            flat = data.reshape(-1)
            flat[:: max(2, flat.size // 3)] = np.nan
        return (data,)

    @pytest.mark.parametrize("op", ["median", "nanmedian"])
    @pytest.mark.parametrize("shape, dim", [
        ([2, 3], 1),
        ([4, 6], 0),
        ([3, 4, 5], -1),
        ([3, 4, 5], 1),
        ([7], 0),
        ([2, 3, 4], None),
    ])
    @pytest.mark.parametrize("keepdim", [None, False, True])
    @pytest.mark.parametrize("dtype, with_nan", [
        (np.float32, False),
        (np.float32, True),
        (np.float64, True),
        (np.int32, False),
        (np.int64, False),
    ])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_median(self, op, shape, dim, keepdim, dtype, with_nan, ie_device, precision, ir_version):
        if dim is None and keepdim is not None:
            pytest.skip("keepdim is only used together with dim")
        self._test(aten_median(op, dim, keepdim),
                   "aten::" + op,
                   ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"shape": shape, "dtype": dtype, "with_nan": with_nan},
                   trace_model=True,
                   )
