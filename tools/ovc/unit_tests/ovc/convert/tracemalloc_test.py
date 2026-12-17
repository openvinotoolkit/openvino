# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import tempfile
import tracemalloc
from pathlib import Path
from unittest.mock import patch

import openvino.opset13 as ops
from openvino import Model
from openvino.tools.ovc.convert import convert_model
from openvino.tools.ovc.error import Error
from unit_tests.ovc.unit_test_with_mocked_telemetry import UnitTestWithMockedTelemetry


class TestTracemalloc(UnitTestWithMockedTelemetry):
    def setUp(self):
        super().setUp()
        if tracemalloc.is_tracing():
            self.skipTest("tracemalloc is already tracing this process")
        self.addCleanup(tracemalloc.stop)
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self.model_path = Path(tmp_dir.name, "model.pb")
        self.model_path.write_bytes(b"not a model")
        param = ops.parameter([1], name="x")
        self.model = Model([ops.relu(param)], [param])

    def test_verbose_conversion_stops_tracing(self):
        with patch("openvino.tools.ovc.convert_impl.driver", return_value=self.model):
            convert_model(self.model_path, verbose=True)

        self.assertFalse(tracemalloc.is_tracing())

    def test_failed_verbose_conversion_stops_tracing(self):
        with self.assertRaisesRegex(Error, "Cannot recognize input model"):
            convert_model(self.model_path, verbose=True)

        self.assertFalse(tracemalloc.is_tracing())

    def test_verbose_conversion_keeps_tracing_started_by_the_caller(self):
        tracemalloc.start()
        with patch("openvino.tools.ovc.convert_impl.driver", return_value=self.model):
            convert_model(self.model_path, verbose=True)

        self.assertTrue(tracemalloc.is_tracing())
