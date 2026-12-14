# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import contextlib
import io
import logging
import tempfile
from pathlib import Path
from unittest.mock import patch

import openvino.opset13 as ops
from openvino import Model
from openvino.tools.ovc.convert import convert_model
from openvino.tools.ovc.logger import get_logger_state, restore_logger_state
from unit_tests.ovc.unit_test_with_mocked_telemetry import UnitTestWithMockedTelemetry


class TestLoggerHandler(UnitTestWithMockedTelemetry):
    def test_every_conversion_formats_logs_with_the_ovc_handler(self):
        self.addCleanup(restore_logger_state, get_logger_state())
        logging.getLogger().handlers = []
        library_logger = logging.getLogger("ovc_logger_handler_test")
        library_logger.setLevel(25)
        self.addCleanup(library_logger.setLevel, logging.NOTSET)

        param = ops.parameter([1], name="x")
        model = Model([ops.relu(param)], [param])

        def driver(argv, non_default_params):
            library_logger.error("failed %s", "node")
            library_logger.log(25, "notice %s", "node")
            return model

        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir, "model.pb")
            model_path.write_bytes(b"not a model")
            with patch("openvino.tools.ovc.convert_impl.driver", side_effect=driver), \
                    contextlib.redirect_stderr(stderr):
                convert_model(model_path)
                convert_model(model_path)

        self.assertEqual(stderr.getvalue().splitlines(), [
            "[ ERROR ]  failed node",
            "[ Level 25 ]  notice node",
        ] * 2)
        self.assertEqual(logging.getLogger().handlers, [])
