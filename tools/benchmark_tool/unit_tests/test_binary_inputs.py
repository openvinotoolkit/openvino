# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from openvino import Layout, PartialShape, Type
from openvino.tools.benchmark.utils.inputs_filling import get_binary_tensors
from openvino.tools.benchmark.utils.utils import AppInputInfo


def fill_from_files(tmp_path, arrays, shape, layout, element_type):
    info = AppInputInfo()
    info.name = 'data'
    info.layout = Layout(layout)
    info.partial_shape = PartialShape(shape)
    info.element_type = element_type
    batch_size = shape[info.layout.get_index_by_name('N')] if info.layout.has_name('N') else 1

    paths = []
    for i, array in enumerate(arrays):
        path = tmp_path / f'{i}.bin'
        array.tofile(path)
        paths.append(str(path))
    return get_binary_tensors(paths, info, [batch_size])


@pytest.mark.parametrize('shape,layout', [
    ([1, 6], 'ND'),
    ([2, 6], 'ND'),
    ([4], 'N'),
    ([2, 2, 3], 'HNW'),
    ([2, 3], 'DN'),
    ([3, 2, 4], '...NC'),
    ([2, 3], '...N'),
    ([2, 3], 'HW'),
])
@pytest.mark.parametrize('dtype,element_type', [(np.float32, Type.f32), (np.uint8, Type.u8), (np.int64, Type.i64)])
def test_single_file_is_fed_unchanged(tmp_path, shape, layout, dtype, element_type):
    data = np.arange(1, np.prod(shape) + 1, dtype=dtype).reshape(shape)
    tensor, = fill_from_files(tmp_path, [data], shape, layout, element_type)
    np.testing.assert_array_equal(tensor.data, data)


@pytest.mark.parametrize('shape,layout', [([3, 4], 'NC'), ([2, 3, 2], 'HNW'), ([2, 3], '...N')])
@pytest.mark.parametrize('num_files', [2, 3])
def test_batch_items_are_taken_from_files_in_turn(tmp_path, shape, layout, num_files):
    axis = Layout(layout).get_index_by_name('N') % len(shape)
    arrays = [np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 100 * i for i in range(num_files)]
    expected = np.stack([arrays[b % num_files].take(b, axis=axis) for b in range(shape[axis])], axis=axis)
    tensors = fill_from_files(tmp_path, arrays, shape, layout, Type.f32)
    np.testing.assert_array_equal(tensors[0].data, expected)


@pytest.mark.parametrize('shape,layout,element_type,num_bytes', [
    ([1, 16], 'ND', Type.u4, 8),
    ([2, 8], 'ND', Type.i4, 8),
    ([8, 2], 'DN', Type.u4, 8),
    ([2, 8], 'HW', Type.u4, 8),
    ([2, 8], 'ND', Type.u1, 2),
    ([2, 4], 'ND', Type.u2, 2),
    ([1, 3], 'ND', Type.u4, 2),  # the last byte is padded
    ([3, 3], 'ND', Type.u4, 5),  # batch items are not aligned to bytes
])
def test_single_packed_file_is_fed_unchanged(tmp_path, shape, layout, element_type, num_bytes):
    data = np.arange(1, num_bytes + 1, dtype=np.uint8)
    tensor, = fill_from_files(tmp_path, [data], shape, layout, element_type)
    assert list(tensor.shape) == shape
    assert tensor.element_type == element_type
    np.testing.assert_array_equal(tensor.data.flatten(), data)


@pytest.mark.parametrize('shape,layout', [([2, 8], 'ND'), ([1, 2, 8], 'CNW')])
def test_packed_batch_items_are_taken_from_files_in_turn(tmp_path, shape, layout):
    arrays = [np.arange(8, dtype=np.uint8) + 100 * i for i in range(2)]
    tensors = fill_from_files(tmp_path, arrays, shape, layout, Type.u4)
    np.testing.assert_array_equal(tensors[0].data.flatten(), [0, 1, 2, 3, 104, 105, 106, 107])


@pytest.mark.parametrize('shape,layout,num_bytes', [([8, 2], 'DN', 8), ([2, 3], 'ND', 3)])
def test_unaligned_packed_batch_items_from_several_files_are_rejected(tmp_path, shape, layout, num_bytes):
    arrays = [np.zeros(num_bytes, dtype=np.uint8)] * 2
    with pytest.raises(Exception, match='not aligned to bytes'):
        fill_from_files(tmp_path, arrays, shape, layout, Type.u4)


def test_file_size_mismatch_is_rejected(tmp_path):
    with pytest.raises(Exception, match='but model expects'):
        fill_from_files(tmp_path, [np.zeros(5, dtype=np.float32)], [1, 6], 'ND', Type.f32)
