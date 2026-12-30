# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from sys import platform

import numpy as np
import openvino as ov
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest


class TestRFFTN(PytorchLayerTest):
    def _prepare_input(self):
        return (self.random.randn(*self.input_shape),)

    def create_model(self, dim, s, norm):
        class aten_fft_rfftn(torch.nn.Module):
            def __init__(self, dim, s, norm):
                super().__init__()
                self.dim = dim
                self.s = s
                self.norm = norm

            def forward(self, x):
                rfftn = torch.fft.rfftn(x, s=self.s, dim=self.dim, norm=self.norm)
                r = rfftn.real
                i = rfftn.imag
                irfftn = torch.fft.irfftn(torch.complex(r, i), s=self.s, dim=self.dim, norm=self.norm)
                return irfftn, r, i


        return (
            aten_fft_rfftn(dim, s, norm),
            ["aten::fft_irfftn", "aten::complex", "aten::fft_rfftn", "aten::real", "aten::imag"],
        )

    @pytest.mark.parametrize("input_shape", [[64, 49], [64, 50], [64, 64, 49]])
    @pytest.mark.parametrize("dim", [[0, -1], [-2, -1], None, [0, 1]])
    @pytest.mark.parametrize("s", [None, [-1, 49], [64, -1], [64, 49], [5, 1]])
    @pytest.mark.parametrize("norm", ["forward", "backward", "ortho", None])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.skipif(platform == 'darwin', reason="Ticket - 122182")
    def test_rfftn(self, ie_device, precision, ir_version, input_shape, dim, s, norm):
        self.input_shape = input_shape
        # Unfrozen test would fail due to issues with prim::GetAttr containing lists, strings or none.
        self._test(*self.create_model(dim, s, norm), ie_device, precision, ir_version, custom_eps=1e-3)


class aten_fft(torch.nn.Module):
    def __init__(self, op, n, dim, norm, in_complex=False):
        super().__init__()
        self.n = n
        self.dim = dim
        self.norm = norm
        self.op = op
        if in_complex:
            self.forward = self.forward_complex

    def forward(self, x):
        res = self.op(x, self.n, dim=self.dim, norm=self.norm)
        if res.dtype.is_complex:
            return torch.view_as_real(res)
        return res

    def forward_complex(self, x):
        x = torch.view_as_complex(x)
        res = self.op(x, self.n, dim=self.dim, norm=self.norm)
        if res.dtype.is_complex:
            return torch.view_as_real(res)
        return res


class TestFFT(PytorchLayerTest):
    def _prepare_input(self):
        return (self.random.randn(*self.input_shape),)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("input_shape", [[67], [80], [12, 14], [9, 6, 3]])
    @pytest.mark.parametrize("n", [None, 50, 6])
    @pytest.mark.parametrize("dim", [-1, 0])
    @pytest.mark.parametrize("norm", [None, "forward", "backward", "ortho"])
    @pytest.mark.parametrize("op,aten_name,in_complex", [
        (torch.fft.fft, "aten::fft_fft", True),
        (torch.fft.fft, "aten::fft_fft", False),
        pytest.param(torch.fft.hfft, "aten::fft_hfft", True, marks=pytest.mark.skip(reason="Not supported yet.")),
        (torch.fft.rfft, "aten::fft_rfft", False),
        (torch.fft.ifft, "aten::fft_ifft", True),
        pytest.param(torch.fft.ihfft, "aten::fft_ihfft", False, marks=pytest.mark.skip(reason="Not supported yet.")),
        (torch.fft.irfft, "aten::fft_irfft", True),
    ])
    def test_1d(self, ie_device, precision, ir_version, input_shape, op, n, dim, norm, aten_name, in_complex):
        if op in [torch.fft.rfft, torch.fft.irfft] and n is not None and input_shape[dim] < n:
            pytest.skip("Signal size greater than input size is not supported yet")
        if in_complex:
            self.input_shape = input_shape + [2]
        else:
            self.input_shape = input_shape
        m = aten_fft(op, n, dim, norm, in_complex)
        self._test(m, aten_name, ie_device,
                   precision, ir_version, trace_model=True, dynamic_shapes=False, custom_eps=1e-3)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("input_shape", [[20, 30], [15, 20, 30], [10, 15, 20, 30]])
    @pytest.mark.parametrize("s", [None, (10, 10)])
    @pytest.mark.parametrize("dim", [(0, 1), (-2, -1)])
    @pytest.mark.parametrize("norm", [None, "forward", "backward", "ortho"])
    @pytest.mark.parametrize("op,aten_name,in_complex", [
        (torch.fft.fft2, "aten::fft_fft2", True),
        (torch.fft.fft2, "aten::fft_fft2", False),
        pytest.param(torch.fft.hfft2, "aten::fft_hfft2", True, marks=pytest.mark.skip(reason="Not supported yet.")),
        (torch.fft.rfft2, "aten::fft_rfft2", False),
        (torch.fft.ifft2, "aten::fft_ifft2", True),
        pytest.param(torch.fft.ihfft2, "aten::fft_ihfft2", False, marks=pytest.mark.skip(reason="Not supported yet.")),
        (torch.fft.irfft2, "aten::fft_irfft2", True),
    ])
    def test_2d(self, ie_device, precision, ir_version, input_shape, op, s, dim, norm, aten_name, in_complex):
        if in_complex:
            self.input_shape = input_shape + [2]
        else:
            self.input_shape = input_shape
        m = aten_fft(op, s, dim, norm, in_complex)
        self._test(m, aten_name, ie_device,
                   precision, ir_version, trace_model=True, dynamic_shapes=False, custom_eps=1e-3)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("input_shape,s,dim", [
        ((4, 5), None, None),
        ((4, 5), None, (0,)),
        ((4, 5), None, (0, -1)),
        ((4, 5, 6), None, None),
        ((4, 5, 6), None, (0,)),
        ((4, 5, 6), None, (0, -1)),
        ((4, 5, 6, 7), None, None),
        ((4, 5, 6, 7), None, (0,)),
        ((4, 5, 6, 7), None, (0, -1)),
        ((4, 5, 6, 7, 8, 4), None, None),
        ((4, 5, 6, 7, 8), None, (1, 3, 4)),
        ((4, 5, 6), None, (1,)),
        ((4,), None, (0,)),
        ((4, 5, 60, 70), (10, 10), None),
        ((40, 50, 6, 7), (10, 10), (0, 1)),
    ])
    @pytest.mark.parametrize("norm", [None, "forward", "backward", "ortho"])
    @pytest.mark.parametrize("op,aten_name,in_complex", [
        (torch.fft.fftn, "aten::fft_fftn", True),
        (torch.fft.fftn, "aten::fft_fftn", False),
        pytest.param(torch.fft.hfftn, "aten::fft_hfftn", True, marks=pytest.mark.skip(reason="Not supported yet.")),
        (torch.fft.rfftn, "aten::fft_rfftn", False),
        (torch.fft.ifftn, "aten::fft_ifftn", True),
        pytest.param(torch.fft.ihfftn, "aten::fft_ihfftn", False, marks=pytest.mark.skip(reason="Not supported yet.")),
        (torch.fft.irfftn, "aten::fft_irfftn", True),
    ])
    def test_nd(self, ie_device, precision, ir_version, input_shape, op, s, dim, norm, aten_name, in_complex):
        if in_complex:
            self.input_shape = input_shape + (2,)
        else:
            self.input_shape = input_shape
        m = aten_fft(op, s, dim, norm, in_complex)
        self._test(m, aten_name, ie_device,
                   precision, ir_version, trace_model=True, dynamic_shapes=False, custom_eps=1e-3)


@pytest.mark.nightly
@pytest.mark.precommit_torch_export
@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
class TestFFTC2R(PytorchLayerTest):
    def setup_method(self):
        self._reset_random_state()

    @staticmethod
    def _decompose(model, x, dynamic_shapes=None):
        exported = torch.export.export(model, (x,), dynamic_shapes=dynamic_shapes).run_decompositions()
        op = torch.ops.aten._fft_c2r.default
        assert any(node.op == "call_function" and node.target == op for node in exported.graph.nodes), exported.graph
        return exported

    @staticmethod
    def _compare(compiled, model, x):
        np.testing.assert_allclose(compiled([x.numpy()])[0], model(x).numpy(), atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("op,size,dim", [
        (torch.fft.irfft, None, -1),
        (torch.fft.irfft, 6, 1),
        (torch.fft.irfft, 5, 0),
        (torch.fft.irfft, 5, -1),
        (torch.fft.irfft, 9, -1),
        (torch.fft.irfft2, None, (1, 2)),
        (torch.fft.irfft2, (3, 7), (1, -1)),
        (torch.fft.irfftn, None, (2, 0, 1)),
        (torch.fft.irfftn, (3, 4, 7), (0, 1, 2)),
    ])
    def test_decomposed_irfft(self, ie_device, precision, ir_version, op, size, dim, norm):
        model = aten_fft(op, size, dim, norm, in_complex=True)
        x = self.random.torch_randn(3, 4, 5, 2)
        exported = self._decompose(model, x)
        compiled = ov.Core().compile_model(ov.convert_model(exported), ie_device, {"INFERENCE_PRECISION_HINT": "f32"})
        self._compare(compiled, model, x)

    def test_half_precision_normalization(self, ie_device, precision, ir_version, norm):
        model = aten_fft(torch.fft.irfft2, None, (1, 2), norm, in_complex=True)
        x = torch.zeros(2, 256, 129, 2, dtype=torch.float16)
        # The transform size overflows FP16, while the second normalized DC term underflows it.
        x[0, 0, 0, 0] = 256
        x[1, 0, 0, 0] = 2**-10
        exported = self._decompose(model, x)
        converted = ov.convert_model(exported, input=list(x.shape))
        compiled = ov.Core().compile_model(converted, ie_device, {"INFERENCE_PRECISION_HINT": "f32"})
        result = compiled([x.numpy()])[0]
        assert result.dtype == np.float16
        # PyTorch CPU implements the FFT for the float32 reference.
        np.testing.assert_array_equal(result, model(x.float()).half().numpy())

    @pytest.mark.parametrize("op,size,dim", [
        (torch.fft.irfft, None, -1),
        (torch.fft.irfft2, (3, 7), (1, -1)),
    ])
    def test_double_precision(self, ie_device, precision, ir_version, op, size, dim, norm):
        model = aten_fft(op, size, dim, norm, in_complex=True)
        x = torch.from_numpy(self.random.randn(3, 4, 5, 2, dtype=np.float64))
        exported = self._decompose(model, x)
        converted = ov.convert_model(exported)
        assert converted.output(0).get_element_type() == ov.Type.f64
        compiled = ov.Core().compile_model(converted, ie_device, {"INFERENCE_PRECISION_HINT": "f32"})
        result = compiled([x.numpy()])[0]
        assert result.dtype == np.float64
        # v9::IRDFT computes in f32 internally, so compare within f32 tolerance.
        np.testing.assert_allclose(result, model(x).numpy(), atol=1e-5, rtol=1e-5)

    def test_dynamic_signal_size(self, ie_device, precision, ir_version, norm):
        model = aten_fft(torch.fft.irfft2, None, (1, -1), norm, in_complex=True)
        x = self.random.torch_randn(3, 4, 5, 2)
        dynamic_shapes = ({1: torch.export.Dim("height", min=2), 2: torch.export.Dim("bins", min=3)},)
        exported = self._decompose(model, x, dynamic_shapes)
        compiled = ov.Core().compile_model(ov.convert_model(exported), ie_device, {"INFERENCE_PRECISION_HINT": "f32"})
        self._compare(compiled, model, x)
        self._compare(compiled, model, self.random.torch_randn(3, 6, 4, 2))

    def test_signal_padding(self, ie_device, precision, ir_version, norm):
        model = aten_fft(torch.fft.irfft, 12, -1, norm, in_complex=True)
        exported = self._decompose(model, self.random.torch_randn(3, 7, 2))
        # Export with the full spectrum so IRDFT handles the missing bins at inference.
        converted = ov.convert_model(exported)
        converted.reshape([3, -1, 2])
        compiled = ov.Core().compile_model(converted, ie_device, {"INFERENCE_PRECISION_HINT": "f32"})
        self._compare(compiled, model, self.random.torch_randn(3, 5, 2))


@pytest.mark.nightly
@pytest.mark.precommit_torch_export
@pytest.mark.parametrize("axes,rows,last_dim_size", [
    ([1], 2, 2**32 + 6),
    ([0, 1], 2, 2**32 + 6),
    ([0, 1], 2**32 + 2, 6),
])
def test_fft_c2r_int64_signal_size(ie_device, precision, ir_version, axes, rows, last_dim_size):
    class FFTC2R(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten._fft_c2r.default(torch.view_as_complex(x), axes, 2, last_dim_size)

    # Reshape the converted graph to check large dimensions without allocating the tensors.
    x = torch.empty(2, 4, 2, device="meta")
    exported = torch.export.export(FFTC2R(), (x,), dynamic_shapes=({0: torch.export.Dim.DYNAMIC},))
    converted = ov.convert_model(exported)
    converted.reshape([rows, 4, 2])
    assert list(converted.output(0).shape) == [rows, last_dim_size]
