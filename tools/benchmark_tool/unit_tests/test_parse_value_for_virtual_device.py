# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import unittest

from openvino.tools.benchmark.utils.utils import parse_value_for_virtual_device


class TestParseValueForVirtualDevice(unittest.TestCase):
    def test_auto_single_value_is_preserved(self):
        values = {'AUTO': 'f32'}
        parse_value_for_virtual_device('AUTO', values)
        self.assertEqual(values, {'AUTO': 'f32'})

    def test_auto_with_hw_devices_keeps_virtual_device_value(self):
        values = {'AUTO': 'f32', 'CPU': 'f32'}
        parse_value_for_virtual_device('AUTO', values)
        self.assertEqual(values, {'AUTO': 'f32'})

    def test_hetero_with_hw_devices_keeps_virtual_device_value(self):
        values = {'HETERO': '2', 'CPU': '2'}
        parse_value_for_virtual_device('HETERO', values)
        self.assertEqual(values, {'HETERO': '2'})

    def test_auto_explicit_hw_device_value_is_formatted(self):
        values = {'CPU': 'f32'}
        parse_value_for_virtual_device('AUTO', values)
        self.assertEqual(values, {'AUTO': '{CPU:f32}'})

    def test_multi_formats_hw_device_values(self):
        values = {'MULTI': '2', 'CPU': '2', 'GPU': '4'}
        parse_value_for_virtual_device('MULTI', values)
        self.assertEqual(values, {'MULTI': '{CPU:2,GPU:4}'})

    def test_multi_single_value_is_preserved(self):
        values = {'MULTI': '2'}
        parse_value_for_virtual_device('MULTI', values)
        self.assertEqual(values, {'MULTI': '2'})

    def test_empty_values_unchanged(self):
        values = {}
        parse_value_for_virtual_device('AUTO', values)
        self.assertEqual(values, {})


if __name__ == '__main__':
    unittest.main()
