# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import openvino as ov
import openvino.opset8 as opset

from openvino.tools.benchmark.utils.utils import get_inputs_info


def make_model():
    param = opset.parameter([1, 3, 8, 8], ov.Type.f32, name="pixel_values")
    param.output(0).set_names({"input.1", "87"})
    return ov.Model([opset.relu(param)], [param], "model")


def make_dynamic_model():
    param = opset.parameter([-1, 3, 8, 8], ov.Type.f32, name="pixel_values")
    param.output(0).set_names({"input.1", "87"})
    return ov.Model([opset.relu(param)], [param], "model")


def make_two_input_model():
    pixel_values = opset.parameter([1, 3, 8, 8], ov.Type.f32, name="pixel_values")
    pixel_values.output(0).set_names({"input.1", "87"})
    attention_mask = opset.parameter([1, 77], ov.Type.i64, name="attention_mask")
    return ov.Model([opset.relu(pixel_values), opset.convert(attention_mask, ov.Type.i32)],
                    [pixel_values, attention_mask], "model")


def all_names(model):
    port = model.input()
    return sorted(port.get_names()) + [port.node.friendly_name]


class TestGetInputsInfo(unittest.TestCase):
    def test_shape_accepts_any_input_name(self):
        model = make_model()
        for name in all_names(model):
            with self.subTest(name=name):
                info, reshape = get_inputs_info(f"{name}[2,3,8,8]", "", "", 0, "", "", model.inputs)
                self.assertTrue(reshape)
                self.assertEqual(info[0].partial_shape, ov.PartialShape([2, 3, 8, 8]))

    def test_layout_accepts_any_input_name(self):
        model = make_model()
        for name in all_names(model):
            with self.subTest(name=name):
                info, _ = get_inputs_info("", "", f"{name}[NHWC]", 0, "", "", model.inputs)
                self.assertEqual(info[0].layout, ov.Layout("NHWC"))

    def test_data_shape_accepts_any_input_name(self):
        model = make_dynamic_model()
        for name in all_names(model):
            with self.subTest(name=name):
                info, _ = get_inputs_info("", f"{name}[4,3,8,8]", "", 0, "", "", model.inputs)
                self.assertEqual(info[0].data_shapes, [ov.Shape([4, 3, 8, 8])])

    def test_mean_and_scale_accept_any_input_name(self):
        model = make_model()
        for name in all_names(model):
            with self.subTest(name=name):
                info, _ = get_inputs_info("", "", "", 0, f"{name}[2,2,2]", f"{name}[1,1,1]", model.inputs)
                np.testing.assert_array_equal(info[0].scale, [2.0, 2.0, 2.0])
                np.testing.assert_array_equal(info[0].mean, [1.0, 1.0, 1.0])

    def test_unknown_input_name_is_rejected(self):
        model = make_model()
        arguments = {
            "shape": ("pixel_valuez[2,3,8,8]", "", "", "", ""),
            "data_shape": ("", "pixel_valuez[2,3,8,8]", "", "", ""),
            "layout": ("", "", "pixel_valuez[NCHW]", "", ""),
            "scale": ("", "", "", "pixel_valuez[2,2,2]", ""),
            "mean": ("", "", "", "", "pixel_valuez[1,1,1]"),
        }
        for option, (shape, data_shape, layout, scale, mean) in arguments.items():
            with self.subTest(option=option):
                with self.assertRaisesRegex(Exception, "pixel_valuez"):
                    get_inputs_info(shape, data_shape, layout, 0, scale, mean, model.inputs)

    def test_two_inputs_with_and_without_tensor_names(self):
        model = make_two_input_model()
        info, reshape = get_inputs_info("input.1[2,3,8,8],attention_mask[2,77]", "", "[N...]", 0, "", "", model.inputs)
        self.assertTrue(reshape)
        self.assertEqual(info[0].partial_shape, ov.PartialShape([2, 3, 8, 8]))
        self.assertEqual(info[1].partial_shape, ov.PartialShape([2, 77]))
        self.assertEqual(info[0].layout, ov.Layout("N..."))
        self.assertEqual(info[1].layout, ov.Layout("N..."))

    def test_several_names_of_one_input_are_rejected(self):
        model = make_model()
        with self.assertRaisesRegex(Exception, "Multiple values"):
            get_inputs_info("87[2,3,8,8],input.1[4,3,8,8]", "", "", 0, "", "", model.inputs)
        with self.assertRaisesRegex(Exception, "Multiple values"):
            get_inputs_info("", "", "pixel_values[NCHW],87[NHWC]", 0, "", "", model.inputs)
        with self.assertRaisesRegex(Exception, "Multiple values"):
            get_inputs_info("", "", "", 0, "87[1,2,3],input.1[4,5,6]", "", model.inputs)
        with self.assertRaisesRegex(Exception, "Multiple values"):
            get_inputs_info("", "", "", 0, "", "input.1[4,5,6],pixel_values[1,2,3]", model.inputs)

    def test_named_mean_and_scale_override_value_for_all_inputs(self):
        model = make_model()
        info, _ = get_inputs_info("", "", "[NCHW]", 0, "[2,2,2],input.1[4,4,4]", "[1,1,1],87[3,3,3]", model.inputs)
        np.testing.assert_array_equal(info[0].scale, [4.0, 4.0, 4.0])
        np.testing.assert_array_equal(info[0].mean, [3.0, 3.0, 3.0])

    def test_data_shapes_from_several_names_are_combined(self):
        model = make_dynamic_model()
        info, _ = get_inputs_info("", "87[2,3,8,8],input.1[4,3,8,8]", "", 0, "", "", model.inputs)
        self.assertEqual(info[0].data_shapes, [ov.Shape([2, 3, 8, 8]), ov.Shape([4, 3, 8, 8])])

    def test_values_without_name_apply_to_all_inputs(self):
        model = make_model()
        info, reshape = get_inputs_info("[2,3,8,8]", "", "[NCHW]", 0, "[2,2,2]", "[1,1,1]", model.inputs)
        self.assertTrue(reshape)
        self.assertEqual(info[0].partial_shape, ov.PartialShape([2, 3, 8, 8]))
        self.assertEqual(info[0].layout, ov.Layout("NCHW"))
        np.testing.assert_array_equal(info[0].scale, [2.0, 2.0, 2.0])
        np.testing.assert_array_equal(info[0].mean, [1.0, 1.0, 1.0])


if __name__ == '__main__':
    unittest.main()
