# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from sys import platform

import numpy as np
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


class TestFFTFreq(PytorchLayerTest):
    def _prepare_input(self, input_shape=(5,), out_dtype=None):
        inputs = [np.zeros(input_shape, dtype=np.float32)]
        if out_dtype is not None:
            inputs.append(np.zeros(input_shape, dtype=out_dtype))
        return inputs

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("n", [0, 1, 2, 7, 8])
    @pytest.mark.parametrize("d", [None, 1.0, 0.1, -0.5, 2])
    @pytest.mark.parametrize("dtype", [None, torch.float16, torch.float32, torch.float64])
    def test_fftfreq(self, n, d, dtype, ie_device, precision, ir_version):
        class aten_fft_fftfreq(torch.nn.Module):
            def forward(self, x):
                # x is returned because torch.export conversion removes unused inputs
                if d is None:
                    return torch.fft.fftfreq(n, dtype=dtype), x
                return torch.fft.fftfreq(n, d, dtype=dtype), x

        self._test(aten_fft_fftfreq(), "aten::fft_fftfreq", ie_device, precision, ir_version, trace_model=True)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_fftfreq_large_d(self, ie_device, precision, ir_version):
        class aten_fft_fftfreq_large_d(torch.nn.Module):
            def forward(self, x):
                # n * d does not fit in f32, but the frequencies do. They are scaled up because the comparison
                # would accept zeros instead of such small values.
                return torch.fft.fftfreq(8, 1e38, dtype=torch.float32) * 1e38, x

        self._test(aten_fft_fftfreq_large_d(), "aten::fft_fftfreq", ie_device, precision, ir_version, trace_model=True)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("default_dtype", [torch.float32, torch.float64])
    def test_fftfreq_default_dtype(self, default_dtype, ie_device, precision, ir_version):
        class aten_fft_fftfreq(torch.nn.Module):
            def forward(self, x):
                return torch.fft.fftfreq(8, 0.1), x

        initial_dtype = torch.get_default_dtype()
        torch.set_default_dtype(default_dtype)
        try:
            self._test(aten_fft_fftfreq(), "aten::fft_fftfreq", ie_device, precision, ir_version, trace_model=True)
        finally:
            torch.set_default_dtype(initial_dtype)

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    @pytest.mark.parametrize("n", [1, 2, 7, 8])
    @pytest.mark.parametrize("out_dtype", ["float32", "float64"])
    def test_fftfreq_out(self, n, out_dtype, ie_device, precision, ir_version):
        class aten_fft_fftfreq_out(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.out_op = PytorchLayerTest.out_variant(torch.fft.fftfreq, torch.ops.aten.fft_fftfreq.out)

            def forward(self, x, out):
                return self.out_op(n, 0.1, out=out), out, x

        self._test(aten_fft_fftfreq_out(), "aten::fft_fftfreq", ie_device, precision, ir_version, trace_model=True,
                   kwargs_to_prepare_input={"input_shape": (n,), "out_dtype": out_dtype})

    # torch.export needs constant n and d. The model is scripted because tracing would make d a constant too.
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("n", [0, 1, 2, 7, 8])
    @pytest.mark.parametrize("numerator", [1.0, -0.5])
    @pytest.mark.parametrize("dtype", [None, torch.float64])
    def test_fftfreq_computed_args(self, n, numerator, dtype, ie_device, precision, ir_version):
        class aten_fft_fftfreq_computed(torch.nn.Module):
            def __init__(self, numerator, dtype):
                super().__init__()
                self.numerator = numerator
                self.dtype = dtype

            def forward(self, x):
                return torch.fft.fftfreq(x.shape[0], self.numerator / x.shape[1], dtype=self.dtype)

        self._test(aten_fft_fftfreq_computed(numerator, dtype), "aten::fft_fftfreq", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"input_shape": (n, 3)})

    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.parametrize("ref_dtype", ["float32", "float64"])
    def test_fftfreq_prim_dtype(self, ref_dtype, ie_device, precision, ir_version):
        class aten_fft_fftfreq_prim_dtype(torch.nn.Module):
            def forward(self, x, ref):
                return torch.fft.fftfreq(x.shape[0], 0.1, dtype=ref.dtype)

        self._test(aten_fft_fftfreq_prim_dtype(), "aten::fft_fftfreq", ie_device, precision, ir_version,
                   kwargs_to_prepare_input={"input_shape": (7,), "out_dtype": ref_dtype})
