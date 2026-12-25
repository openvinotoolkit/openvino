# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from openvino import Layout, PartialShape, Shape, Type
from openvino.tools.benchmark.utils.inputs_filling import get_input_data
from openvino.tools.benchmark.utils.utils import AppInputInfo


class TestImageInfoTensors(unittest.TestCase):
    def make_input(self, name, layout, shape, data_shapes=()):
        info = AppInputInfo()
        info.name = name
        info.layout = Layout(layout)
        info.element_type = Type.f32
        info.partial_shape = PartialShape(shape)
        info.data_shapes = [Shape(s) for s in data_shapes]
        return info

    def test_static_image_size(self):
        image = self.make_input('image', 'NCHW', [2, 3, 5, 7])
        metadata = self.make_input('info', 'NC', [2, 3])
        inputs = get_input_data([], [image, metadata]).get_next_input()
        np.testing.assert_array_equal(inputs[1].data, [[7, 5, 1], [7, 5, 1]])

    def test_metadata_tracks_dynamic_image_sizes(self):
        image = self.make_input('image', 'NHWC', [1, -1, -1, 3],
                                [[1, 5, 7, 3], [1, 4, 9, 3]])
        metadata = self.make_input('info', 'NC', [1, 2])
        queue = get_input_data([], [metadata, image])
        for dimensions in ([7, 5], [9, 4], [7, 5]):
            np.testing.assert_array_equal(queue.get_next_input()[0].data, [dimensions])

    def test_image_size_from_numpy_file(self):
        image = self.make_input('image', 'NCHW', [1, 3, -1, -1])
        metadata = self.make_input('info', 'NC', [1, 3])
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'image.npy'
            np.save(path, np.zeros((1, 3, 4, 9), dtype=np.float32))
            queue = get_input_data([f'image:{path}'], [metadata, image])
        np.testing.assert_array_equal(queue.get_next_input()[0].data, [[9, 4, 1]])

    @unittest.skipUnless(find_spec('cv2'), 'PNG inputs require OpenCV')
    def test_metadata_tracks_png_dimensions(self):
        import cv2

        image = self.make_input('image', 'NCHW', [1, 3, -1, -1])
        metadata = self.make_input('info', 'NC', [1, 3])
        with TemporaryDirectory() as directory:
            for index, (height, width) in enumerate([(10, 16), (20, 30)]):
                path = Path(directory) / f'{index}.png'
                self.assertTrue(cv2.imwrite(str(path), np.zeros((height, width, 3), dtype=np.uint8)))
            queue = get_input_data([f'image:{directory}'], [image, metadata])
            for width, height in [(16, 10), (30, 20), (16, 10)]:
                inputs = queue.get_next_input()
                self.assertEqual(list(inputs[0].shape), [1, 3, height, width])
                np.testing.assert_array_equal(inputs[1].data, [[width, height, 1]])

    def test_batched_metadata_tracks_dynamic_image_sizes(self):
        image = self.make_input('image', 'NCHW', [2, 3, -1, -1],
                                [[2, 3, 5, 7], [2, 3, 4, 9]])
        metadata = self.make_input('info', 'NC', [2, 3])
        queue = get_input_data([], [image, metadata])
        for width, height in [(7, 5), (9, 4), (7, 5)]:
            inputs = queue.get_next_input()
            self.assertEqual(list(inputs[0].shape), [2, 3, height, width])
            np.testing.assert_array_equal(inputs[1].data, [[width, height, 1], [width, height, 1]])
