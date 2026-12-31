# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from openvino import Layout, PartialShape, Shape, Type
from openvino.tools.benchmark.utils.inputs_filling import get_input_data
from openvino.tools.benchmark.utils.utils import AppInputInfo


def make_input(name, layout, partial_shape, data_shapes):
    info = AppInputInfo()
    info.name = name
    info.layout = Layout(layout)
    info.element_type = Type.f32
    info.partial_shape = PartialShape(partial_shape)
    info.data_shapes = [Shape(shape) for shape in data_shapes]
    return info


@pytest.mark.parametrize("batch, expected_row", [
    (1, [7, 5, 1]),
    (3, [7, 5]),
    (2, [7, 5, 1, 1]),
])
def test_static_image_info(batch, expected_row):
    image = make_input("image", "NCHW", [batch, 3, 5, 7], [])
    info = make_input("im_info", "NC", [batch, len(expected_row)], [])
    queue = get_input_data([], [image, info])

    for _ in range(2):
        np.testing.assert_array_equal(queue.get_next_input()[1].data, [expected_row] * batch)


@pytest.mark.parametrize("image_shapes, info_shape, info_shapes, expected", [
    ([[1, 3, 5, 7]], [1, 3], [], [[[7, 5, 1]]]),
    (
        [[1, 3, 5, 7], [2, 3, 8, 11]],
        [-1, -1],
        [[1, 2], [2, 4]],
        [[[7, 5]], [[11, 8, 1, 1], [11, 8, 1, 1]]],
    ),
    (
        [[1, 3, 5, 7], [1, 3, 8, 11]],
        [1, 3],
        [],
        [[[7, 5, 1]], [[11, 8, 1]]],
    ),
])
def test_dynamic_image_info(image_shapes, info_shape, info_shapes, expected):
    image = make_input("image", "NCHW", [-1, 3, -1, -1], image_shapes)
    info = make_input("im_info", "NC", info_shape, info_shapes)
    queue = get_input_data([], [image, info])

    for rows in expected * 2:
        np.testing.assert_array_equal(queue.get_next_input()[1].data, rows)


def test_static_image_with_dynamic_info_shapes():
    image = make_input("image", "NCHW", [1, 3, 5, 7], [])
    info = make_input("im_info", "NC", [1, -1], [[1, 2], [1, 3]])
    queue = get_input_data([], [image, info])

    for row in [[7, 5], [7, 5, 1]] * 2:
        np.testing.assert_array_equal(queue.get_next_input()[1].data, [row])
