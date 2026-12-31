# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Collection
from numbers import Number

import pytest
import torch
from pytorch_layer_test_class import PytorchLayerTest


class TestTensorSplit(PytorchLayerTest):
    def _prepare_input(self):
        return (self.random.rand(*self.input_shape),)

    def create_model(self, splits, axis):
        class aten_tensor_split(torch.nn.Module):
            def __init__(self, splits, dim) -> None:
                super().__init__()
                self.splits = splits
                self.dim = dim
                num_outs = None
                if isinstance(splits, Number):
                    num_outs = splits
                elif isinstance(splits, Collection):
                    num_outs = len(splits) + 1
                self.forward = getattr(self, f"forward_{num_outs}")

            def forward_2(self, input_tensor):
                a, b = torch.tensor_split(input_tensor, self.splits, dim=self.dim)
                return a, b

            def forward_3(self, input_tensor):
                a, b, c = torch.tensor_split(input_tensor, self.splits, dim=self.dim)
                return a, b, c

            def forward_4(self, input_tensor):
                a, b, c, d = torch.tensor_split(input_tensor, self.splits, dim=self.dim)
                return a, b, c, d

        return aten_tensor_split(splits, axis), "aten::tensor_split"

    @pytest.mark.parametrize("input_shape", [(2, 1, 8), (3, 5, 7, 11)])
    @pytest.mark.parametrize(
        "splits",
        [
            # 1, Does not work for 1 - no list_unpack present in the graph
            2,
            3,
            4,
            [2],
            [5],
            [-1],
            [-5],
            [1, 3],
            [1, 3, 5],
            [5, -1, 7],
        ],
    )
    @pytest.mark.parametrize("axis", [0, 1, -1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_tensor_split(self, input_shape, splits, axis, ie_device, precision, ir_version):
        self.input_shape = input_shape
        self._test(*self.create_model(splits, axis), ie_device, precision, ir_version)

    @pytest.mark.parametrize("input_shape", [(2, 7), (3, 5, 7, 11)])
    @pytest.mark.parametrize("splits", [2, 3, 4, [1, 3]])
    @pytest.mark.parametrize("axis", [0, -1])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_tensor_split_convert_model(self, input_shape, splits, axis, ie_device, precision, ir_version):
        # convert_model runs SmartReshape, which used to drop the static number of outputs
        # for integer sections and make compilation fail.
        self.input_shape = input_shape
        self._test(*self.create_model(splits, axis), ie_device, precision, ir_version,
                   use_convert_model=True, trace_model=True)

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_tensor_split_large_axis(self, ie_device, precision, ir_version):
        # The chunk lengths fit in i32, but axis length + sections - 1 does not.
        # The input has no elements, so nothing large is allocated.
        self.input_shape = (0, 2**31 - 2)
        self._test(*self.create_model(3, 1), ie_device, precision, ir_version,
                   use_convert_model=True, trace_model=True, dynamic_shapes=False)
