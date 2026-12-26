# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import logging
import tempfile
from pathlib import Path

from openvino.tools.ovc.convert import convert_model
from openvino.tools.ovc.error import Error
from openvino.tools.ovc.logger import get_logger_state, restore_logger_state
from unit_tests.ovc.unit_test_with_mocked_telemetry import UnitTestWithMockedTelemetry


class TestLoggerState(UnitTestWithMockedTelemetry):
    def test_failed_conversion_keeps_the_root_logger_state(self):
        self.addCleanup(restore_logger_state, get_logger_state())
        logging.getLogger().setLevel(logging.INFO)
        state = get_logger_state()

        with tempfile.TemporaryDirectory() as tmp_dir:
            model = Path(tmp_dir, "model.pb")
            model.write_bytes(b"not a model")
            with self.assertRaisesRegex(Error, "Cannot recognize input model"):
                convert_model(model)

        self.assertEqual(get_logger_state(), state)
