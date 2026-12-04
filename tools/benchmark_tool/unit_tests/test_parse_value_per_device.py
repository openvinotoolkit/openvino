# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest

from openvino.tools.benchmark.utils.utils import parse_value_per_device

DEVICES = ['CPU', 'GPU']


@pytest.mark.parametrize('value, expected', [
    ('CPU:4', {'CPU': '4'}),
    ('4', {'CPU': '4', 'GPU': '4'}),
    ('CPU:4,GPU:8', {'CPU': '4', 'GPU': '8'}),
    ('', {}),
])
def test_valid_value(value, expected):
    assert parse_value_per_device(DEVICES, value, 'nstreams') == expected


@pytest.mark.parametrize('value', [
    'NPU:4',            # unknown device
    'CPU:4:8',          # extra colon must not be silently dropped
    'CPU:4,GPU:8:16',   # extra colon among valid values
])
def test_malformed_value_is_rejected(value):
    with pytest.raises(Exception):
        parse_value_per_device(DEVICES, value, 'nstreams')
