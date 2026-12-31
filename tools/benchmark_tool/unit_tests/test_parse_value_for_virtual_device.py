# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import unittest

from openvino.tools.benchmark.utils.constants import (
    AUTO_DEVICE_NAME,
    HETERO_DEVICE_NAME,
    MULTI_DEVICE_NAME,
)
from openvino.tools.benchmark.utils.utils import parse_value_for_virtual_device


class TestParseValueForVirtualDevice(unittest.TestCase):
    def test_plain_value_for_virtual_device_is_kept(self):
        for device in (AUTO_DEVICE_NAME, MULTI_DEVICE_NAME, HETERO_DEVICE_NAME):
            values = {device: '2'}
            parse_value_for_virtual_device(device, values)
            self.assertEqual(values, {device: '2'})

    def test_virtual_device_value_survives_hardware_device_entries(self):
        values = {AUTO_DEVICE_NAME: 'f32', 'CPU': 'f16'}
        parse_value_for_virtual_device(AUTO_DEVICE_NAME, values)
        self.assertEqual(values, {AUTO_DEVICE_NAME: 'f32'})

    def test_hardware_device_entries_are_wrapped(self):
        values = {'CPU': 'f32', 'GPU': 'f32'}
        parse_value_for_virtual_device(AUTO_DEVICE_NAME, values)
        self.assertEqual(values, {AUTO_DEVICE_NAME: '{CPU:f32,GPU:f32}'})

    def test_multi_device_drops_its_own_entry_when_hardware_devices_are_given(self):
        values = {MULTI_DEVICE_NAME: '2', 'CPU': '4'}
        parse_value_for_virtual_device(MULTI_DEVICE_NAME, values)
        self.assertEqual(values, {MULTI_DEVICE_NAME: '{CPU:4}'})


if __name__ == '__main__':
    unittest.main()
