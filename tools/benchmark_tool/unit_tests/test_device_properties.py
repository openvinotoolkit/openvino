# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import unittest

from openvino.tools.benchmark.utils.utils import device_properties_to_string, string_to_device_properties


class TestStringToDeviceProperties(unittest.TestCase):
    def test_device_names(self):
        self.assertEqual(string_to_device_properties('{CPU:{NUM_STREAMS:3},GPU:{NUM_STREAMS:2}}'),
                         {'CPU': {'NUM_STREAMS': '3'}, 'GPU': {'NUM_STREAMS': '2'}})

    def test_device_names_with_an_id_keep_the_id(self):
        self.assertEqual(string_to_device_properties('{GPU.0:{NUM_STREAMS:3},GPU.1:{NUM_STREAMS:2}}'),
                         {'GPU.0': {'NUM_STREAMS': '3'}, 'GPU.1': {'NUM_STREAMS': '2'}})

    def test_flat_value(self):
        self.assertEqual(string_to_device_properties('{GPU.0:3}'), {'GPU.0': '3'})

    def test_several_properties_per_device(self):
        self.assertEqual(string_to_device_properties('{GPU.0:{NUM_STREAMS:3,PERFORMANCE_HINT:LATENCY}}'),
                         {'GPU.0': {'NUM_STREAMS': '3', 'PERFORMANCE_HINT': 'LATENCY'}})

    def test_empty_string(self):
        self.assertEqual(string_to_device_properties(''), {})

    def test_round_trip_with_device_properties_to_string(self):
        config = {'GPU.0': {'NUM_STREAMS': '3'}, 'GPU.1': {'NUM_STREAMS': '2'}}
        self.assertEqual(string_to_device_properties(device_properties_to_string(config)), config)


if __name__ == '__main__':
    unittest.main()
