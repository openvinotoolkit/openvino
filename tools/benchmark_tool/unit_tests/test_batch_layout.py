# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import unittest

import openvino as ov
from openvino import opset13 as ops
from openvino.tools.benchmark.utils.inputs_filling import get_group_batch_sizes
from openvino.tools.benchmark.utils.utils import get_inputs_info, get_network_batch_size


def input_info(shape, layout, batch=0, data_shapes=''):
    param = ops.parameter(shape, ov.Type.f32, name='data')
    param.output(0).set_names({'data'})
    model = ov.Model([ops.relu(param)], [param])
    return get_inputs_info('', data_shapes, f'data[{layout}]', batch, '', '', model.inputs)


class TestBatchLayout(unittest.TestCase):
    def test_batch_size(self):
        for layout, shape, expected in [
            ('CN', [3, 4], 4),
            ('...N', [3, 4], 4),
            ('N...', [3, 4], 3),
            ('CH', [3, 4], 1),
            ('...NC', [2, 3, 4], 3),
        ]:
            with self.subTest(layout=layout):
                inputs, _ = input_info(shape, layout)
                self.assertEqual(get_network_batch_size(inputs), ov.Dimension(expected))
                self.assertEqual(get_group_batch_sizes(inputs), [expected])

    def test_resize(self):
        for layout, shape, expected in [
            ('...N', [3, 4], [3, 8]),
            ('CN', [3, 4], [3, 8]),
            ('N...', [3, 4], [8, 4]),
            ('...NC', [2, 3, 4], [2, 8, 4]),
        ]:
            with self.subTest(layout=layout):
                inputs, reshape = input_info(shape, layout, batch=8)
                self.assertTrue(reshape)
                self.assertEqual(inputs[0].partial_shape, ov.PartialShape(expected))

    def test_dynamic_batch_groups(self):
        inputs, _ = input_info([3, -1], '...N', data_shapes='data[3,2][3,5]')
        self.assertTrue(get_network_batch_size(inputs).is_dynamic)
        self.assertEqual(get_group_batch_sizes(inputs), [2, 5])

    def test_inconsistent_batches(self):
        first, _ = input_info([3, 4], '...N')
        second, _ = input_info([3, 5], 'CN')
        for get_batch in (get_network_batch_size, get_group_batch_sizes):
            with self.subTest(helper=get_batch.__name__):
                with self.assertRaisesRegex(Exception, 'batch is different'):
                    get_batch(first + second)

    def test_resize_without_batch_axis(self):
        with self.assertRaisesRegex(RuntimeError, 'batch cannot be set'):
            input_info([3, 4], 'CH', batch=8)


if __name__ == '__main__':
    unittest.main()
