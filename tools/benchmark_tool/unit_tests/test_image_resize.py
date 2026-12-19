# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import unittest
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from openvino import Layout, PartialShape, Type

from openvino.tools.benchmark.utils import inputs_filling
from openvino.tools.benchmark.utils.inputs_filling import get_image_tensors
from openvino.tools.benchmark.utils.utils import AppInputInfo


def make_input_info(height, width):
    info = AppInputInfo()
    info.name = 'image'
    info.element_type = Type.u8
    info.layout = Layout('NCHW')
    info.partial_shape = PartialShape([1, 3, height, width])
    return info


@unittest.skipUnless(find_spec('cv2'), 'opencv-python is required to load images')
class TestImageResize(unittest.TestCase):
    # model input is 4 rows (H) by 6 columns (W)
    height, width = 4, 6

    def fill(self, image_height, image_width):
        import cv2

        with TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, 'image.png')
            image = np.arange(image_height * image_width * 3, dtype=np.uint8).reshape(image_height, image_width, 3)
            cv2.imwrite(path, image)
            with patch.object(inputs_filling.logger, 'warning') as warning:
                tensors = get_image_tensors([path], make_input_info(self.height, self.width), [1])
        return image, tensors, warning

    def test_image_with_model_size_is_not_resized(self):
        image, tensors, warning = self.fill(self.height, self.width)

        warning.assert_not_called()
        self.assertEqual(len(tensors), 1)
        np.testing.assert_array_equal(tensors[0].data[0], image.transpose((2, 0, 1)))

    def test_image_with_swapped_size_is_resized(self):
        # a 6 x 4 (portrait) image has the model's dimensions swapped and must be resized, not rejected
        _, tensors, warning = self.fill(self.width, self.height)

        warning.assert_called_once()
        self.assertEqual(list(tensors[0].shape), [1, 3, self.height, self.width])

    def test_image_with_other_size_is_resized(self):
        _, tensors, warning = self.fill(10, 10)

        warning.assert_called_once()
        self.assertEqual(list(tensors[0].shape), [1, 3, self.height, self.width])


if __name__ == '__main__':
    unittest.main()
