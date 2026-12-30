# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
from pytorch_layer_test_class import PytorchLayerTest
import numpy as np
import openvino as ov
import random
import torch


@pytest.mark.parametrize('input_data', ({'repeats': 1, 'dim': 0},
                                        {'repeats': 2, 'dim': 2},
                                        {'repeats': [2, 3], 'dim': 1},
                                        {'repeats': [3, 2, 1], 'dim': 3},
                                        {'repeats': 2, 'dim': None},
                                        {'repeats': [36], 'dim': None}))
class TestRepeatInterleaveConstRepeats(PytorchLayerTest):

    def _prepare_input(self):
        return (self.random.randn(2, 2, 3, 3),)

    def create_model_const_repeat(self, repeats, dim):
        class aten_repeat_interleave_const_repeat(torch.nn.Module):

            def __init__(self) -> None:
                super().__init__()
                self.repeats = torch.tensor(repeats, dtype=torch.int)
                self.dim = dim

            def forward(self, input_tensor):
                return input_tensor.repeat_interleave(self.repeats, self.dim)


        return aten_repeat_interleave_const_repeat(), "aten::repeat_interleave"

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_repeat_interleave_const_repeats(self, ie_device, precision, ir_version, input_data):
        repeats = input_data['repeats']
        if type(repeats) is list and len(repeats) == 1:
            repeats = [random.randint(1, 5) for _ in range(repeats[0])]

        dim = input_data['dim']
        self._test(*self.create_model_const_repeat(repeats, dim),
                   ie_device, precision, ir_version)

@pytest.mark.parametrize('input_data', ({'repeats': np.array([1]).astype(np.int32), 'dim': 0},
                                        {'repeats': np.array(1).astype(np.int32), 'dim': 1},
                                        {'repeats': np.array([2]).astype(np.int32), 'dim': 2},
                                        {'repeats': np.array(2).astype(np.int32), 'dim': 1},
                                        {'repeats': np.array([3]).astype(np.int32), 'dim': None}))
class TestRepeatInterleaveNonConstRepeats(PytorchLayerTest):

    def _prepare_input(self):
        return (self.random.randn(2, 2, 3, 3), self.repeats)

    def create_model_non_const_repeat(self, dim):
        class aten_repeat_interleave_non_const_repeat(torch.nn.Module):

            def __init__(self) -> None:
                super().__init__()
                self.dim = dim

            def forward(self, input_tensor, repeats):
                return input_tensor.repeat_interleave(repeats, self.dim)


        return aten_repeat_interleave_non_const_repeat(), "aten::repeat_interleave"

    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_repeat_interleave_non_const_repeats(self, ie_device, precision, ir_version, input_data):
        self.repeats = input_data['repeats']
        dim = input_data['dim']
        self._test(*self.create_model_non_const_repeat(dim),
                   ie_device, precision, ir_version, dynamic_shapes=False)


class TestRepeatInterleaveTensorRepeats(PytorchLayerTest):
    def _prepare_input(self):
        return (self.random.randn(10), self.repeats)

    def create_model_non_const_repeat(self, dim):
        class aten_repeat_interleave_non_const_repeat(torch.nn.Module):

            def __init__(self) -> None:
                super().__init__()
                self.dim = dim

            def forward(self, input_tensor, repeats):
                return input_tensor.repeat_interleave(repeats, self.dim)

        return aten_repeat_interleave_non_const_repeat(), "aten::repeat_interleave"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize('input_data', ({'repeats': np.array([2, 3, 4, 1, 2, 4, 6, 7, 4, 3]).astype(np.int32), 'dim': None},
                                            {'repeats': np.array([3, 7, 1, 9, 4, 6, 2, 8, 5, 0]).astype(np.int32), 'dim': None}))
    def test_repeat_interleave_tensor_repeats(self, ie_device, precision, ir_version, input_data):
        self.repeats = input_data['repeats']
        dim = input_data['dim']
        self._test(*self.create_model_non_const_repeat(dim),
                   ie_device, precision, ir_version, dynamic_shapes=False)


class TestRepeatInterleaveTensorRepeatsWithDim(PytorchLayerTest):
    input_shape = (2, 3, 4)

    def _prepare_input(self):
        return (self.random.randn(*self.input_shape), self.repeats)

    def _resolve_input_shape_dtype(self, om, ov_inputs, dynamic_shapes):
        self.op_types = {op.get_type_name() for op in om.get_ops()}
        return super()._resolve_input_shape_dtype(om, ov_inputs, dynamic_shapes)

    def create_model(self, dim):
        class aten_repeat_interleave_tensor_repeats_dim(torch.nn.Module):

            def __init__(self) -> None:
                super().__init__()
                self.dim = dim

            def forward(self, input_tensor, repeats):
                return input_tensor.repeat_interleave(repeats, self.dim)

        return aten_repeat_interleave_tensor_repeats_dim(), "aten::repeat_interleave"

    def create_int_model(self, dim):
        class aten_repeat_interleave_int_repeats_dim(torch.nn.Module):

            def __init__(self) -> None:
                super().__init__()
                self.dim = dim

            def forward(self, input_tensor, repeats):
                return input_tensor.repeat_interleave(int(repeats.item()), self.dim)

        return aten_repeat_interleave_int_repeats_dim(), "aten::repeat_interleave"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("dynamic_shapes", [True, False])
    @pytest.mark.parametrize("dtype", [np.int32, np.int64])
    @pytest.mark.parametrize("repeats,dim", [([1, 2, 3], 1),
                                             ([2, 0, 1, 3], -1),
                                             ([0, 0], 0),
                                             ([2], -2),
                                             ([0, 1, 2] * 8, None)])
    def test_repeat_interleave_tensor_repeats_with_dim(self, ie_device, precision, ir_version, repeats, dim, dtype,
                                                       dynamic_shapes):
        if self.use_torch_export() and dynamic_shapes and len(repeats) == 1:
            pytest.skip("torch.export can't mark a dimension of size 1 as dynamic")
        self.repeats = np.array(repeats, dtype=dtype)
        dynamic = torch.export.Dim.DYNAMIC
        self._test(*self.create_model(dim), ie_device, precision, ir_version, dynamic_shapes=dynamic_shapes,
                   dynamic_shapes_for_export={"input_tensor": (dynamic,) * 3,
                                              "repeats": (dynamic,)} if dynamic_shapes else {})

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_repeat_interleave_skewed_repeats(self, ie_device, precision, ir_version):
        # memory must depend on the output size, not on dim_size * max(repeats)
        self.input_shape = (100, 2)
        self.repeats = np.zeros(100, dtype=np.int64)
        self.repeats[50] = 1000
        self._test(*self.create_model(0), ie_device, precision, ir_version)
        assert "Bucketize" in self.op_types and "NonZero" not in self.op_types

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("dim", [1, -1])
    def test_repeat_interleave_int_repeats_unknown_rank(self, ie_device, precision, ir_version, dim):
        # the scripted model has no shapes during translation, int repeats must still use Tile
        self.repeats = np.array([3], dtype=np.int64)
        self._test(*self.create_int_model(dim), ie_device, precision, ir_version, dynamic_shapes=False)
        assert "Tile" in self.op_types and "Bucketize" not in self.op_types

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("dim_shape", [[], [1], [1, 1]])
    def test_repeat_interleave_dim_from_one_element_tensor(self, ie_device, precision, ir_version, dim_shape):
        class aten_repeat_interleave_dim_from_tensor(torch.nn.Module):
            def forward(self, input_tensor, repeats, dim):
                return input_tensor.repeat_interleave(repeats, int(dim))

        repeats = np.array([1, 0, 2], dtype=np.int64)
        self._prepare_input = lambda: (self.random.randn(2, 3, 4), repeats, np.ones(dim_shape, dtype=np.int64))
        self._test(aten_repeat_interleave_dim_from_tensor(), "aten::repeat_interleave", ie_device, precision,
                   ir_version, dynamic_shapes=False)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("dim_shape", [[], [1], [1, 1]])
    def test_repeat_interleave_int_repeats_dim_from_one_element_tensor(self, ie_device, precision, ir_version,
                                                                       dim_shape):
        class aten_repeat_interleave_int_repeats_dim_from_tensor(torch.nn.Module):
            def forward(self, input_tensor, dim):
                return input_tensor.repeat_interleave(2, int(dim))

        self._prepare_input = lambda: (self.random.randn(2, 3, 4), np.ones(dim_shape, dtype=np.int64))
        self._test(aten_repeat_interleave_int_repeats_dim_from_tensor(), "aten::repeat_interleave", ie_device,
                   precision, ir_version, dynamic_shapes=False)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("dim_shape", [[], [1], [1, 1]])
    def test_repeat_interleave_const_repeats_dim_from_one_element_tensor(self, ie_device, precision, ir_version,
                                                                         dim_shape):
        class aten_repeat_interleave_const_repeats_dim_from_tensor(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.repeats = torch.tensor([1, 0, 2])
                self.dim = torch.ones(dim_shape, dtype=torch.long)

            def forward(self, input_tensor):
                return input_tensor.repeat_interleave(self.repeats, int(self.dim))

        self._prepare_input = lambda: (self.random.randn(2, 3, 4),)
        # freezing the model would replace int(self.dim) with a constant
        self._test(aten_repeat_interleave_const_repeats_dim_from_tensor(), "aten::repeat_interleave", ie_device,
                   precision, ir_version, dynamic_shapes=False, freeze_model=False)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("dim", [1, -2, None])
    @pytest.mark.parametrize("repeats_op", ["full", "arange"])
    def test_repeat_interleave_folded_repeats(self, ie_device, precision, ir_version, repeats_op, dim):
        # with static shapes repeats and the output length don't depend on any input value
        class aten_repeat_interleave_folded_repeats(torch.nn.Module):
            def forward(self, input_tensor):
                size = input_tensor.numel() if dim is None else input_tensor.shape[dim]
                repeats = torch.full((size,), 2) if repeats_op == "full" else torch.arange(size)
                return input_tensor.repeat_interleave(repeats, dim)

        self._prepare_input = lambda: (self.random.randn(2, 3, 4),)
        self._test(aten_repeat_interleave_folded_repeats(), "aten::repeat_interleave", ie_device, precision, ir_version,
                   trace_model=True, dynamic_shapes=False)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("dim", [0, None])
    def test_repeat_interleave_repeats_changed_in_loop(self, ie_device, precision, ir_version, dim):
        class aten_repeat_interleave_repeats_changed_in_loop(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dim = dim

            def forward(self, input_tensor, count):
                repeats = torch.ones(4, dtype=torch.long)
                result = input_tensor.sum()
                for i in range(int(count.item())):
                    if i >= 0:
                        result = result + input_tensor.repeat_interleave(repeats, self.dim).sum()
                    repeats.add_(1)
                return result

        self._prepare_input = lambda: (np.ones(4, dtype=np.float32), np.array([3], dtype=np.int64))
        self._test(aten_repeat_interleave_repeats_changed_in_loop(), "aten::repeat_interleave", ie_device, precision,
                   ir_version, dynamic_shapes=False)

    def create_nested_model(self, dim):
        class aten_repeat_interleave_nested(torch.nn.Module):

            def __init__(self) -> None:
                super().__init__()
                self.dim = dim

            def forward(self, input_tensor, repeats):
                if input_tensor.sum() > 0:
                    result = input_tensor.repeat_interleave(repeats, self.dim)
                else:
                    result = input_tensor
                return result

        return aten_repeat_interleave_nested(), "aten::repeat_interleave"

    def create_const_model(self, repeats, dim):
        class aten_repeat_interleave_const_repeats(torch.nn.Module):

            def __init__(self) -> None:
                super().__init__()
                self.repeats = torch.from_numpy(repeats)
                self.dim = dim

            def forward(self, input_tensor):
                return input_tensor.repeat_interleave(self.repeats, self.dim)

        return aten_repeat_interleave_const_repeats(), "aten::repeat_interleave"

    def convert_scripted(self, repeats_kind, dim, input_shape, repeats):
        inputs = [("input_tensor.1", ov.PartialShape(input_shape), ov.Type.f32)]
        if repeats_kind == "constant":
            model = self.create_const_model(repeats, dim)[0]
        else:
            model = self.create_nested_model(dim)[0] if repeats_kind == "nested" else self.create_model(dim)[0]
            inputs.append(("repeats.1", ov.PartialShape(repeats.shape), ov.Type(repeats.dtype)))
        # script the model, as tracing runs it and torch rejects the invalid repeats itself
        return ov.convert_model(torch.jit.script(model), dynamo=False, input=inputs)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("dim", [0, None])
    @pytest.mark.parametrize("repeats_kind", ["input", "nested", "constant"])
    @pytest.mark.parametrize("repeats,message", [
        (np.array([[1, 0], [2, 1]], dtype=np.int64), "repeats must be a scalar or a 1D tensor"),
        (np.array([1, 0, 2, 1], dtype=np.float32), "repeats must have int32 or int64 type"),
        (np.array([1, 0, 2, 1], dtype=np.int16), "repeats must have int32 or int64 type")])
    def test_repeat_interleave_invalid_repeats_fails(self, ie_device, precision, ir_version, repeats, message,
                                                     repeats_kind, dim):
        with pytest.raises(ov.frontend.OpConversionFailure, match=message):
            self.convert_scripted(repeats_kind, dim, [4], repeats)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("dim", [0, None])
    @pytest.mark.parametrize("dtype", [np.int32, np.int64])
    @pytest.mark.parametrize("repeats_kind", ["input", "nested", "constant"])
    @pytest.mark.parametrize("repeats", [2, [1, 0, 2, 1]])
    def test_repeat_interleave_known_repeats_type(self, ie_device, precision, ir_version, repeats, repeats_kind, dtype,
                                                  dim):
        input_tensor = np.arange(4, dtype=np.float32)
        repeats = np.array(repeats, dtype=dtype)
        ov_model = self.convert_scripted(repeats_kind, dim, [4], repeats)
        inputs = (input_tensor,) if repeats_kind == "constant" else (input_tensor, repeats)
        result = ov.Core().compile_model(ov_model, ie_device)(inputs)[0]
        expected = torch.from_numpy(input_tensor).repeat_interleave(torch.from_numpy(repeats), dim)
        assert np.array_equal(result, expected.numpy())


class TestRepeatInterleaveWithOutputSize(PytorchLayerTest):
    def _prepare_input(self):
        return (np.array([[1, 2], [3, 4]]), )

    def create_model(self, dim, repeats, output_size):
        class aten_repeat_interleave_output_size(torch.nn.Module):
            def __init__(self, dim, repeats, output_size) -> None:
                super().__init__()
                self.dim = dim
                self.repeats = torch.tensor(repeats, dtype=torch.int)
                self.output_size = output_size

            def forward(self, input_tensor):
                return input_tensor.repeat_interleave(self.repeats, self.dim, output_size=self.output_size)

        return aten_repeat_interleave_output_size(dim, repeats, output_size), "aten::repeat_interleave"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize('input_data', ({'repeats': 2, 'dim': None, "output_size": 8},
                                            {'repeats': 3, 'dim': 1, "output_size": 6},
                                            {"repeats": [1, 2], "dim": 0, "output_size": 3}))
    def test_repeat_interleave_tensor_repeats(self, ie_device, precision, ir_version, input_data):
        repeats = input_data['repeats']
        dim = input_data['dim']
        output_size = input_data["output_size"]
        self._test(*self.create_model(dim, repeats, output_size),
                   ie_device, precision, ir_version, dynamic_shapes=False)
