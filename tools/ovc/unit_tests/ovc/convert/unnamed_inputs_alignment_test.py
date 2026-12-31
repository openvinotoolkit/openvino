# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse

import numpy as np

from openvino import PartialShape, Type
from openvino.tools.ovc.convert_impl import normalize_inputs
from openvino.tools.ovc.error import Error
from openvino.tools.ovc.moc_frontend.extractor import convert_params_lists_to_dicts, fe_input_user_data_repack
from unit_tests.ovc.unit_test_with_mocked_telemetry import UnitTestWithMockedTelemetry


class _FakePlace:
    def __init__(self, names):
        self._names = names

    def get_names(self):
        return self._names

    def is_equal_data(self, other):
        return self is other


class _FakeInputModel:
    def __init__(self, input_names):
        self._inputs = {name: _FakePlace([name]) for name in input_names}

    def get_inputs(self):
        return list(self._inputs.values())

    def get_place_by_tensor_name(self, name):
        return self._inputs.get(name)

    def get_place_by_operation_name(self, name):
        return None


class TestUnnamedInputsAlignment(UnitTestWithMockedTelemetry):
    @staticmethod
    def _normalize(user_input):
        argv = argparse.Namespace(input=user_input)
        normalize_inputs(argv)
        return argv

    def test_first_shape_second_type(self):
        argv = self._normalize([([1, 3, 128, 128],), np.int32])
        self.assertEqual(argv.placeholder_shapes, [PartialShape([1, 3, 128, 128]), None])
        self.assertEqual(argv.placeholder_data_types, [None, Type.i32])

        model = _FakeInputModel(["inp0", "inp1"])
        shapes_dict, types_dict = convert_params_lists_to_dicts(
            model, argv.placeholder_shapes, argv.placeholder_data_types
        )
        self.assertEqual(shapes_dict, {"inp0": PartialShape([1, 3, 128, 128]), "inp1": None})
        self.assertEqual(types_dict, {"inp1": Type.i32})

    def test_first_type_second_shape(self):
        argv = self._normalize([(np.int32,), ([1, 10],)])
        self.assertEqual(argv.placeholder_shapes, [None, PartialShape([1, 10])])
        self.assertEqual(argv.placeholder_data_types, [Type.i32, None])

        model = _FakeInputModel(["inp0", "inp1"])
        shapes_dict, types_dict = convert_params_lists_to_dicts(
            model, argv.placeholder_shapes, argv.placeholder_data_types
        )
        self.assertEqual(shapes_dict, {"inp0": None, "inp1": PartialShape([1, 10])})
        self.assertEqual(types_dict, {"inp0": Type.i32})

        repacked_shapes, freeze = fe_input_user_data_repack(
            model, shapes_dict, freeze_placeholder=None, framework="onnx", input_user_data_types=types_dict
        )
        self.assertEqual(freeze, {})
        self.assertEqual(
            repacked_shapes,
            [
                {
                    "node": model.get_place_by_tensor_name("inp0"),
                    "shape": None,
                    "data_type": Type.i32,
                    "input_name": "inp0",
                },
                {
                    "node": model.get_place_by_tensor_name("inp1"),
                    "shape": PartialShape([1, 10]),
                    "input_name": "inp1",
                },
            ],
        )

    def test_first_type_second_partial_shape(self):
        argv = self._normalize([(np.int32,), PartialShape([1, 10])])
        self.assertEqual(argv.placeholder_shapes, [None, PartialShape([1, 10])])
        self.assertEqual(argv.placeholder_data_types, [Type.i32, None])

        model = _FakeInputModel(["inp0", "inp1"])
        shapes_dict, types_dict = convert_params_lists_to_dicts(
            model, argv.placeholder_shapes, argv.placeholder_data_types
        )
        self.assertEqual(shapes_dict, {"inp0": None, "inp1": PartialShape([1, 10])})
        self.assertEqual(types_dict, {"inp0": Type.i32})

    def test_first_omitted_second_type_only(self):
        argv = self._normalize([(None,), np.int32])
        self.assertIsNone(argv.placeholder_shapes)
        self.assertEqual(argv.placeholder_data_types, [None, Type.i32])

        model = _FakeInputModel(["inp0", "inp1"])
        shapes_dict, types_dict = convert_params_lists_to_dicts(
            model, argv.placeholder_shapes, argv.placeholder_data_types
        )
        self.assertEqual(shapes_dict, {"inp0": None, "inp1": None})
        self.assertEqual(types_dict, {"inp1": Type.i32})

    def test_first_shape_second_omitted(self):
        argv = self._normalize([[1, 10], (None,)])
        self.assertEqual(argv.placeholder_shapes, [PartialShape([1, 10]), None])
        self.assertEqual(argv.placeholder_data_types, {})

        model = _FakeInputModel(["inp0", "inp1"])
        shapes_dict, types_dict = convert_params_lists_to_dicts(
            model, argv.placeholder_shapes, argv.placeholder_data_types
        )
        self.assertEqual(shapes_dict, {"inp0": PartialShape([1, 10]), "inp1": None})
        self.assertEqual(types_dict, {})

    def test_all_shapes_and_types(self):
        argv = self._normalize([([1, 10], np.float32), ([2, 5], np.int64)])
        self.assertEqual(argv.placeholder_shapes, [PartialShape([1, 10]), PartialShape([2, 5])])
        self.assertEqual(argv.placeholder_data_types, [Type.f32, Type.i64])

        model = _FakeInputModel(["inp0", "inp1"])
        shapes_dict, types_dict = convert_params_lists_to_dicts(
            model, argv.placeholder_shapes, argv.placeholder_data_types
        )
        self.assertEqual(shapes_dict, {"inp0": PartialShape([1, 10]), "inp1": PartialShape([2, 5])})
        self.assertEqual(types_dict, {"inp0": Type.f32, "inp1": Type.i64})

    def test_too_many_unnamed_shapes_raises(self):
        model = _FakeInputModel(["inp0"])
        with self.assertRaisesRegex(Error, "Could not set shape, as model does not have enough inputs."):
            convert_params_lists_to_dicts(model, [None, PartialShape([1, 10])], {})

    def test_too_many_unnamed_types_raises(self):
        model = _FakeInputModel(["inp0"])
        with self.assertRaisesRegex(Error, "Could not set type, as model does not have enough inputs."):
            convert_params_lists_to_dicts(model, None, [None, Type.i32])
