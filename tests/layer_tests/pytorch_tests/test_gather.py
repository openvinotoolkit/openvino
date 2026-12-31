# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest

from pytorch_layer_test_class import PytorchLayerTest


class TestGather(PytorchLayerTest):
    def _prepare_input(self, input_shape, index_shape, axis, out=False):
        import numpy as np
        index = self.random.randint(0, input_shape[axis], index_shape, dtype=np.int64)
        if index.size:
            index.flat[0] = input_shape[axis] - 1
        inp = self.random.randn(*input_shape)
        if out:
            out = np.zeros(index_shape, dtype=inp.dtype)
            return (inp, index, out)
        return (inp, index)

    def create_model(self, axis, out):
        import torch

        class aten_gather(torch.nn.Module):
            def __init__(self, axis, out=False):
                super().__init__()
                self.axis = axis
                if out:
                    self.forward = self.forward_out
                    self.out_op = PytorchLayerTest.out_variant(torch.gather, torch.ops.aten.gather.out)

            def forward(self, x, index):
                return torch.gather(x, self.axis, index)

            def forward_out(self, x, index, out):
                return self.out_op(x, self.axis, index, out=out), out


        return aten_gather(axis, out), "aten::gather"

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("m", [2, 10, 100])
    @pytest.mark.parametrize("n", [2, 10, 100])
    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("out", [True, False])
    def test_gather(self, m, n, axis, out, ie_device, precision, ir_version):
        self._test(*self.create_model(axis, out), ie_device, precision, ir_version, kwargs_to_prepare_input={
            "input_shape": (m, n), "index_shape": (m, n), "axis": axis, "out": out
        })

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("input_shape,index_shape,axis", [
        ((4, 6), (2, 3), 1),
        ((4, 6), (2, 3), 0),
        ((4, 6), (2, 3), -1),
        ((4, 5, 6), (2, 3, 4), 1),
        ((4, 5, 6), (2, 3, 4), -2),
        ((4, 6), (2, 8), 1),
        ((4, 6), (0, 3), 1),
        ((4, 6), (2, 0), 1),
    ])
    @pytest.mark.parametrize("out", [True, False])
    @pytest.mark.parametrize("dynamic_shapes", [True, False])
    def test_gather_smaller_index(self, input_shape, index_shape, axis, out, dynamic_shapes,
                                  ie_device, precision, ir_version):
        import torch

        export_shapes = {}
        # gather.out export requires static sizes; TorchScript still covers dynamic out tensors.
        if dynamic_shapes and not out:
            # torch.export specializes size-0 dimensions, so they cannot be marked dynamic.
            export_shapes = {name: {i: torch.export.Dim.DYNAMIC for i, size in enumerate(shape) if size > 0}
                             for name, shape in (("x", input_shape), ("index", index_shape))}
        self._test(*self.create_model(axis, out), ie_device, precision, ir_version,
                   dynamic_shapes=dynamic_shapes, dynamic_shapes_for_export=export_shapes, kwargs_to_prepare_input={
                       "input_shape": input_shape, "index_shape": index_shape, "axis": axis, "out": out
                   })

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_gather_runtime_shapes(self, ie_device, precision, ir_version):
        import numpy as np
        import openvino as ov
        import torch

        model, _ = self.create_model(1, False)
        example = (self.random.torch_randn(4, 6), torch.zeros(2, 3, dtype=torch.int64))
        if self.use_torch_export():
            dims = {0: torch.export.Dim.DYNAMIC, 1: torch.export.Dim.DYNAMIC}
            source = torch.export.export(model, example, dynamic_shapes={"x": dims, "index": dims})
            converted = ov.convert_model(source)
        else:
            converted = ov.convert_model(torch.jit.script(model), example_input=example,
                                         input=[ov.PartialShape([-1, -1])] * 2)
        compiled = ov.Core().compile_model(converted, ie_device, {"INFERENCE_PRECISION_HINT": "f32"})

        # One compiled model must handle smaller and equal non-gather dims and a larger gather-axis extent.
        for input_shape, index_shape in [((4, 6), (2, 3)), ((4, 6), (4, 3)), ((4, 6), (2, 8))]:
            x = self.random.torch_randn(*input_shape)
            index = torch.arange(np.prod(index_shape)).reshape(index_shape) % input_shape[1]
            index[0, 0] = input_shape[1] - 1
            result = compiled([x.numpy(), index.numpy()])[0]
            np.testing.assert_array_equal(result, model(x, index).numpy())
