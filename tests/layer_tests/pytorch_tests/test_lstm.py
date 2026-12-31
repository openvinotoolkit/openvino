# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from pytorch_layer_test_class import PytorchLayerTest

# torch.nn.modules.rnn performs tensor-to-bool shape checks (input_size and
# hidden_size validation) inside the traced forward pass. The warning is not
# actionable at the test level; shapes are constant for all parametrize cases.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Converting a tensor to a Python boolean:torch.jit.TracerWarning"
)


class aten_lstm(torch.nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, has_bias, bidirectional, batch_first):
        torch.nn.Module.__init__(self)
        self.lstm = torch.nn.LSTM(input_size,
                                  hidden_size,
                                  num_layers,
                                  has_bias,
                                  batch_first,
                                  bidirectional=bidirectional)

    def forward(self, input_tensor, h0, c0):
        return self.lstm(input_tensor, (h0, c0))


class aten_lstm_packed(torch.nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, has_bias, bidirectional, batch_first):
        torch.nn.Module.__init__(self)
        self.rnn = torch.nn.LSTM(input_size=input_size,
                                 hidden_size=hidden_size,
                                 num_layers=num_layers,
                                 batch_first=batch_first,
                                 bidirectional=bidirectional,
                                 bias=has_bias,
                                 )
        self.batch_first = batch_first

    def forward(self, seq, lengths):
        seq1 = torch.nn.utils.rnn.pack_padded_sequence(seq,
                                                       lengths,
                                                       batch_first=self.batch_first)
        seq2, hid2 = self.rnn(seq1)
        seq = torch.nn.utils.rnn.pad_packed_sequence(seq2,
                                                     batch_first=self.batch_first)[0]

        return seq, hid2


class aten_gru(torch.nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, has_bias, bidirectional, batch_first):
        torch.nn.Module.__init__(self)
        self.gru = torch.nn.GRU(input_size,
                                hidden_size,
                                num_layers,
                                has_bias,
                                batch_first,
                                bidirectional=bidirectional)

    def forward(self, input_tensor, h0):
        return self.gru(input_tensor, h0)


class aten_rnn(torch.nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, has_bias, bidirectional, batch_first, nonlinearity):
        torch.nn.Module.__init__(self)
        self.rnn = torch.nn.RNN(input_size,
                                hidden_size,
                                num_layers,
                                nonlinearity=nonlinearity,
                                bias=has_bias,
                                batch_first=batch_first,
                                bidirectional=bidirectional)

    def forward(self, input_tensor, h0):
        return self.rnn(input_tensor, h0)


class TestLSTM(PytorchLayerTest):
    def _prepare_input(self):
        n = self.num_layers
        if self.bidirectional:
            n *= 2
        if self.batch_first:
            input = self.random.randn(3, 5, self.input_size)
        else:
            input = self.random.randn(5, 3, self.input_size)
        h0 = self.random.randn(n, 3, self.hidden_size)
        c0 = self.random.randn(n, 3, self.hidden_size)
        return (input, h0, c0)

    @pytest.mark.parametrize("input_size,hidden_size", [(10, 20),])
    @pytest.mark.parametrize("num_layers", [1, 2, 7])
    @pytest.mark.parametrize("has_bias", [True, False])
    @pytest.mark.parametrize("bidirectional", [True, False])
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_lstm(self, input_size, hidden_size, num_layers, has_bias, bidirectional, batch_first, ie_device, precision, ir_version):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.batch_first = batch_first
        self._test(aten_lstm(input_size, hidden_size, num_layers, has_bias, bidirectional, batch_first).eval(), "aten::lstm",
                   ie_device, precision, ir_version, trace_model=True)


class TestLSTMPacked(PytorchLayerTest):
    def _prepare_input(self):
        batch = 15
        if self.batch_first:
            input = self.random.randn(
                batch, 50, self.input_size)
        else:
            input = self.random.randn(
                50, batch, self.input_size)
        lengths = np.array(list(sorted(self.random.randint(
            1, 50, [batch - 1]).tolist() + [50], reverse=True)), dtype=np.int32)
        return (input, lengths)

    @pytest.mark.parametrize("input_size,hidden_size", [(10, 20),])
    @pytest.mark.parametrize("num_layers", [1, 2, 7])
    @pytest.mark.parametrize("has_bias", [True, False])
    @pytest.mark.parametrize("bidirectional", [True, False])
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    def test_lstm_packed(self, input_size, hidden_size, num_layers, has_bias, bidirectional, batch_first, ie_device, precision, ir_version):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.batch_first = batch_first
        self._test(aten_lstm_packed(input_size, hidden_size, num_layers, has_bias, bidirectional, batch_first),
                   "aten::lstm",
                   ie_device,
                   precision,
                   ir_version,
                   trace_model=True,
                   dynamic_shapes=False  # ticket 131432
                   )


class TestGRU(PytorchLayerTest):
    def _prepare_input(self):
        n = self.num_layers
        if self.bidirectional:
            n *= 2
        if self.batch_first:
            input = self.random.randn(3, 5, self.input_size)
        else:
            input = self.random.randn(5, 3, self.input_size)
        h0 = self.random.randn(n, 3, self.hidden_size)
        return (input, h0)

    @pytest.mark.parametrize("input_size,hidden_size", [(10, 20),])
    @pytest.mark.parametrize("num_layers", [1, 2, 7])
    @pytest.mark.parametrize("has_bias", [True, False])
    @pytest.mark.parametrize("bidirectional", [True, False])
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_gru(self, input_size, hidden_size, num_layers, has_bias, bidirectional, batch_first, ie_device, precision, ir_version):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.batch_first = batch_first
        self._test(aten_gru(input_size, hidden_size, num_layers, has_bias, bidirectional, batch_first).eval(), "aten::gru",
                   ie_device, precision, ir_version, trace_model=True)


class TestRNN(PytorchLayerTest):
    def _prepare_input(self):
        n = self.num_layers
        if self.bidirectional:
            n *= 2
        if self.batch_first:
            input = self.random.randn(3, 5, self.input_size)
        else:
            input = self.random.randn(5, 3, self.input_size)
        h0 = self.random.randn(n, 3, self.hidden_size)
        return (input, h0)

    @pytest.mark.parametrize("input_size,hidden_size", [(10, 20),])
    @pytest.mark.parametrize("num_layers", [1, 2, 7])
    @pytest.mark.parametrize("has_bias", [True, False])
    @pytest.mark.parametrize("bidirectional", [True, False])
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.parametrize("nonlinearity", ["tanh", "relu"])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_rnn(self, input_size, hidden_size, num_layers, has_bias, bidirectional, batch_first, nonlinearity, ie_device, precision, ir_version):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.batch_first = batch_first
        self._test(aten_rnn(input_size, hidden_size, num_layers, has_bias, bidirectional, batch_first, nonlinearity).eval(), f"aten::rnn_{nonlinearity}",
                   ie_device, precision, ir_version, trace_model=True)


class aten_rnn_default_state(torch.nn.Module):
    # No initial state is passed, so torch.export bakes it as a constant zeros tensor
    # with the static batch of the example input.
    def __init__(self, cell, input_size, hidden_size, num_layers, bidirectional, batch_first):
        torch.nn.Module.__init__(self)
        rnn_cls = {"gru": torch.nn.GRU, "lstm": torch.nn.LSTM, "rnn_tanh": torch.nn.RNN}[cell]
        self.rnn = rnn_cls(input_size, hidden_size, num_layers,
                           batch_first=batch_first, bidirectional=bidirectional)

    def forward(self, input_tensor):
        return self.rnn(input_tensor)[0]


class TestRNNDefaultState(PytorchLayerTest):
    def _prepare_input(self):
        if self.batch_first:
            return (self.random.randn(3, 5, 10),)
        return (self.random.randn(5, 3, 10),)

    @pytest.mark.parametrize("cell", ["gru", "lstm", "rnn_tanh"])
    @pytest.mark.parametrize("num_layers", [1, 2])
    @pytest.mark.parametrize("bidirectional", [True, False])
    @pytest.mark.parametrize("batch_first", [True, False])
    @pytest.mark.nightly
    @pytest.mark.precommit
    @pytest.mark.precommit_torch_export
    def test_rnn_default_state(self, cell, num_layers, bidirectional, batch_first, ie_device, precision, ir_version):
        self.batch_first = batch_first
        self._test(aten_rnn_default_state(cell, 10, 20, num_layers, bidirectional, batch_first).eval(),
                   "aten::" + cell, ie_device, precision, ir_version, trace_model=True)
