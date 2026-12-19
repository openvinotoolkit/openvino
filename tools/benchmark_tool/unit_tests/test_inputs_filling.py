# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import tempfile
import unittest

import numpy as np
import openvino as ov

from openvino.tools.benchmark.utils.inputs_filling import get_input_data
from openvino.tools.benchmark.utils.utils import get_inputs_info


def make_model(shape):
    param = ov.opset13.parameter(shape, ov.Type.f32, name="data")
    return ov.Model([ov.opset13.relu(param)], [param])


class TestBinaryAndNumpyInputFilling(unittest.TestCase):
    def check(self, shape, layout, extension):
        model = make_model(shape)
        data = np.arange(1, int(np.prod(shape)) + 1, dtype=np.float32).reshape(shape)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "input." + extension)
            if extension == "bin":
                data.tofile(path)
            else:
                np.save(path, data)
            info, _ = get_inputs_info("", "", f"data[{layout}]", 0, "", "", model.inputs)
            fed = next(iter(get_input_data([path], info).get_next_input().values())).data
        self.assertTrue(np.array_equal(data, fed.reshape(data.shape)),
                        f"{extension} file not fed as stored for shape {shape} layout {layout}")

    def test_bin_batch_first_axis(self):
        self.check([1, 6], "ND", "bin")

    def test_bin_batch_first_axis_multiple_items(self):
        self.check([2, 6], "ND", "bin")

    def test_bin_batch_not_first_axis(self):
        # N is not the first layout axis: used to raise IndexError
        self.check([2, 2, 3], "HNW", "bin")

    def test_bin_batch_only_axis(self):
        self.check([3], "N", "bin")

    def test_bin_nchw(self):
        self.check([2, 3, 4, 5], "NCHW", "bin")

    def test_npy_batch_not_first_axis(self):
        self.check([2, 2, 3], "HNW", "npy")

    def test_npy_batch_first_axis(self):
        self.check([2, 6], "ND", "npy")

    def test_bin_batch_negative_axis_index(self):
        # layouts with an ellipsis report N at a negative index
        self.check([3, 2, 4], "...NW", "bin")

    def test_npy_batch_negative_axis_index(self):
        self.check([3, 2, 4], "...NW", "npy")

    def test_bin_batch_last_axis(self):
        self.check([2, 3], "DN", "bin")


if __name__ == "__main__":
    unittest.main()
