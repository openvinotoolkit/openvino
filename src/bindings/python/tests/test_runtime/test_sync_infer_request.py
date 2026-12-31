# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext as does_not_raise
from copy import deepcopy
import numpy as np
import os
import pytest
import datetime
import openvino.properties as props

import openvino.opset13 as ops
from openvino import (
    Core,
    CompiledModel,
    Model,
    Layout,
    PartialShape,
    Shape,
    Type,
    Tensor,
    compile_model,
)
from openvino import ProfilingInfo
from openvino.preprocess import PrePostProcessor

from tests.utils.helpers import (
    generate_image,
    get_relu_model,
    generate_concat_compiled_model_with_data,
    generate_add_compiled_model,
    generate_abs_compiled_model_with_data,
)


def create_simple_request_and_inputs(device):
    compiled_model = generate_add_compiled_model(device, input_shape=[2, 2])
    request = compiled_model.create_infer_request()

    arr_1 = np.array([[1, 2], [3, 4]], dtype=np.float32)
    arr_2 = np.array([[3, 4], [1, 2]], dtype=np.float32)

    return request, arr_1, arr_2


def test_get_profiling_info(device):
    core = Core()
    param = ops.parameter([1, 3, 32, 32], np.float32, name="data")
    softmax = ops.softmax(param, 1, name="fc_out")
    model = Model([softmax], [param], "test_model")

    core.set_property(device, {props.enable_profiling: True})
    compiled_model = core.compile_model(model, device)
    img = generate_image()
    request = compiled_model.create_infer_request()
    tensor_name = compiled_model.input("data").any_name
    request.infer({tensor_name: img})
    assert request.latency > 0
    prof_info = request.get_profiling_info()
    soft_max_node = next(node for node in prof_info if node.node_type == "Softmax")
    assert soft_max_node
    assert soft_max_node.status == ProfilingInfo.Status.EXECUTED
    assert isinstance(soft_max_node.real_time, datetime.timedelta)
    assert isinstance(soft_max_node.cpu_time, datetime.timedelta)
    assert isinstance(soft_max_node.exec_type, str)


def test_tensor_setter(device):
    core = Core()
    model = get_relu_model()

    compiled_1 = core.compile_model(model=model, device_name=device)
    compiled_2 = core.compile_model(model=model, device_name=device)
    compiled_3 = core.compile_model(model=model, device_name=device)

    img = generate_image()
    tensor = Tensor(img)

    request1 = compiled_1.create_infer_request()
    request1.set_tensor("data", tensor)
    t1 = request1.get_tensor("data")

    assert np.allclose(tensor.data, t1.data, atol=1e-2, rtol=1e-2)

    res = request1.infer({0: tensor})
    key = list(res)[0]
    res_1 = np.sort(res[key])
    t2 = request1.get_output_tensor()
    assert np.allclose(t2.data, res[key].data, atol=1e-2, rtol=1e-2)

    request = compiled_2.create_infer_request()
    res = request.infer({"data": tensor})
    res_2 = np.sort(request.get_output_tensor().data)
    assert np.allclose(res_1, res_2, atol=1e-2, rtol=1e-2)

    request.set_tensor("data", tensor)
    t3 = request.get_tensor("data")
    assert np.allclose(t3.data, t1.data, atol=1e-2, rtol=1e-2)

    request = compiled_3.create_infer_request()
    request.set_tensor(model.inputs[0], tensor)
    t1 = request1.get_tensor(model.inputs[0])

    assert np.allclose(tensor.data, t1.data, atol=1e-2, rtol=1e-2)

    res = request.infer()
    key = list(res)[0]
    res_1 = np.sort(res[key])
    t2 = request1.get_tensor(model.outputs[0])
    assert np.allclose(t2.data, res[key].data, atol=1e-2, rtol=1e-2)


def test_set_tensors(device):
    core = Core()

    param = ops.parameter([1, 3, 32, 32], np.float32, name="data")
    softmax = ops.softmax(param, 1, name="fc_out")
    res = ops.result(softmax, name="res")
    res.output(0).get_tensor().set_names({"res"})
    model = Model([res], [param], "test_model")

    compiled_model = core.compile_model(model, device)

    data1 = generate_image()
    tensor1 = Tensor(data1)
    data2 = np.ones(shape=(1, 3, 32, 32), dtype=np.float32)
    tensor2 = Tensor(data2)
    data3 = np.ones(shape=(1, 3, 32, 32), dtype=np.float32)
    tensor3 = Tensor(data3)
    data4 = np.zeros(shape=(1, 3, 32, 32), dtype=np.float32)
    tensor4 = Tensor(data4)

    request = compiled_model.create_infer_request()
    request.set_tensors({"data": tensor1, "res": tensor2})
    t1 = request.get_tensor("data")
    t2 = request.get_tensor("res")
    assert np.allclose(tensor1.data, t1.data, atol=1e-2, rtol=1e-2)
    assert np.allclose(tensor2.data, t2.data, atol=1e-2, rtol=1e-2)

    request.set_output_tensors({0: tensor2})
    output_node = compiled_model.outputs[0]
    t3 = request.get_tensor(output_node)
    assert np.allclose(tensor2.data, t3.data, atol=1e-2, rtol=1e-2)

    request.set_input_tensors({0: tensor1})
    output_node = compiled_model.inputs[0]
    t4 = request.get_tensor(output_node)
    assert np.allclose(tensor1.data, t4.data, atol=1e-2, rtol=1e-2)

    output_node = compiled_model.inputs[0]
    request.set_tensor(output_node, tensor3)
    t5 = request.get_tensor(output_node)
    assert np.allclose(tensor3.data, t5.data, atol=1e-2, rtol=1e-2)

    request.set_input_tensor(tensor3)
    t6 = request.get_tensor(request.model_inputs[0])
    assert np.allclose(tensor3.data, t6.data, atol=1e-2, rtol=1e-2)

    request.set_input_tensor(0, tensor1)
    t7 = request.get_tensor(request.model_inputs[0])
    assert np.allclose(tensor1.data, t7.data, atol=1e-2, rtol=1e-2)

    request.set_output_tensor(tensor2)
    t8 = request.get_tensor(request.model_outputs[0])
    assert np.allclose(tensor2.data, t8.data, atol=1e-2, rtol=1e-2)

    request.set_output_tensor(0, tensor4)
    t9 = request.get_tensor(request.model_outputs[0])
    assert np.allclose(tensor4.data, t9.data, atol=1e-2, rtol=1e-2)


def test_batched_tensors(device):
    core = Core()

    batch = 4
    one_shape = [1, 2, 2, 2]
    one_shape_size = np.prod(one_shape)
    batch_shape = [batch, 2, 2, 2]

    data1 = ops.parameter(batch_shape, np.float32)
    data1.set_friendly_name("input0")
    data1.get_output_tensor(0).set_names({"tensor_input0"})
    data1.set_layout(Layout("N..."))

    constant = ops.constant([1], np.float32)

    op1 = ops.add(data1, constant)
    op1.set_friendly_name("Add0")

    res1 = ops.result(op1)
    res1.set_friendly_name("Result0")
    res1.get_output_tensor(0).set_names({"tensor_output0"})

    model = Model([res1], [data1])

    compiled_model = core.compile_model(model, device)

    req = compiled_model.create_infer_request()

    # Allocate 8 chunks, set 'user tensors' to 0, 2, 4, 6 chunks
    buffer = np.zeros([batch * 2, *batch_shape[1:]], dtype=np.float32)

    tensors = []
    for i in range(batch):
        # non contiguous memory (i*2)
        tensors.append(Tensor(np.expand_dims(buffer[i * 2], 0), shared_memory=True))

    req.set_input_tensors(tensors)

    with pytest.raises(RuntimeError) as e:
        req.get_tensor("tensor_input0")
    assert "get_tensor shall not be used together with batched set_tensors/set_input_tensors" in str(e.value)

    actual_tensor = req.get_tensor("tensor_output0")
    actual = actual_tensor.data
    for test_num in range(0, 5):
        for i in range(0, batch):
            tensors[i].data[:] = test_num + 10

        req.infer()  # Adds '1' to each element

        # Reference values for each batch:
        _tmp = np.array([test_num + 11] * one_shape_size, dtype=np.float32).reshape([2, 2, 2])

        for idx in range(0, batch):
            assert np.array_equal(actual[idx], _tmp)

    with does_not_raise():
        req.set_tensors("tensor_input0", tensors)
        req.set_tensors(req.model_inputs[0], tensors)


def test_inputs_outputs_property_and_method(device):
    num_inputs = 10
    input_shape = [1]
    params = [ops.parameter(input_shape, np.uint8) for _ in range(num_inputs)]
    model = Model(ops.split(ops.concat(params, 0), 0, num_inputs), params)
    core = Core()
    compiled_model = core.compile_model(model, device)
    request = compiled_model.create_infer_request()
    data = [np.atleast_1d(i) for i in range(num_inputs)]
    results = request.infer(data).values()
    for result, output_tensor in zip(results, request.output_tensors):
        assert np.array_equal(result, output_tensor.data)
    for input_data, input_tensor in zip(data, request.input_tensors):
        assert np.array_equal(input_data, input_tensor.data)
    for input_tensor in request.input_tensors:
        assert list(input_tensor.get_shape()) == input_shape
    for output_tensor in request.output_tensors:
        assert list(output_tensor.get_shape()) == input_shape


@pytest.mark.parametrize("share_inputs", [True, False])
def test_infer_list_as_inputs(device, share_inputs):
    num_inputs = 4
    input_shape = [2, 1]
    dtype = np.float32
    params = [ops.parameter(input_shape, dtype) for _ in range(num_inputs)]
    model = Model(ops.relu(ops.concat(params, 1)), params)
    core = Core()
    compiled_model = core.compile_model(model, device)

    def check_fill_inputs(request, inputs):
        for input_idx in range(len(inputs)):
            assert np.array_equal(request.get_input_tensor(input_idx).data, inputs[input_idx])

    request = compiled_model.create_infer_request()

    inputs = [np.random.normal(size=input_shape).astype(dtype)]
    request.infer(inputs, share_inputs=share_inputs)
    check_fill_inputs(request, inputs)

    inputs = [
        np.random.normal(size=input_shape).astype(dtype) for _ in range(num_inputs)
    ]
    request.infer(inputs, share_inputs=share_inputs)
    check_fill_inputs(request, inputs)


@pytest.mark.parametrize("share_inputs", [True, False])
def test_infer_mixed_keys(device, share_inputs):
    core = Core()
    model = get_relu_model()
    compiled_model = core.compile_model(model, device)

    img = generate_image()
    tensor = Tensor(img)

    data2 = np.ones(shape=img.shape, dtype=np.float32)
    tensor2 = Tensor(data2)

    request = compiled_model.create_infer_request()
    res = request.infer({0: tensor2, "data": tensor}, share_inputs=share_inputs)
    assert np.argmax(res[compiled_model.output()]) == 531


@pytest.mark.parametrize(("ov_type", "numpy_dtype"), [
    (Type.f32, np.float32),
    (Type.f64, np.float64),
    (Type.f16, np.float16),
    (Type.bf16, np.float16),
    (Type.i8, np.int8),
    (Type.u8, np.uint8),
    (Type.i32, np.int32),
    (Type.u32, np.uint32),
    (Type.i16, np.int16),
    (Type.u16, np.uint16),
    (Type.i64, np.int64),
    (Type.u64, np.uint64),
    (Type.boolean, bool),
])
@pytest.mark.parametrize("share_inputs", [True, False])
def test_infer_mixed_values(device, ov_type, numpy_dtype, share_inputs):
    request, tensor1, array1 = generate_concat_compiled_model_with_data(
        device=device, ov_type=ov_type, numpy_dtype=numpy_dtype
    )

    request.infer([tensor1, array1], share_inputs=share_inputs)

    assert np.array_equal(request.output_tensors[0].data, np.concatenate((tensor1.data, array1)))


@pytest.mark.parametrize("numpy_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("share_inputs", [True, False])
@pytest.mark.parametrize("as_dict", [True, False])
def test_infer_bf16_input_from_float_array(device, numpy_dtype, share_inputs, as_dict):
    param = ops.parameter([4], Type.bf16)
    model = Model([ops.convert(param, Type.f32)], [param])
    request = Core().compile_model(model, device).create_infer_request()
    # The values are exact in bf16, so the model must return them unchanged
    data = np.array([1.5, 3.0, -2.0, 0.15625], dtype=numpy_dtype)

    result = request.infer({0: data} if as_dict else [data], share_inputs=share_inputs)

    assert np.array_equal(result[0], data.astype(np.float32))


@pytest.mark.parametrize("numpy_dtype", [np.float16, np.int16, np.uint16])
@pytest.mark.parametrize("share_inputs", [True, False])
@pytest.mark.parametrize("as_dict", [True, False])
@pytest.mark.parametrize("contiguous", [True, False])
def test_infer_bf16_input_from_16bit_array_keeps_raw_bits(device, numpy_dtype, share_inputs, as_dict, contiguous):
    # 2-byte arrays are taken as raw bf16 bits, e.g. bf16 data stored as uint16
    bits = np.array([0x3F80, 0xC000, 0x0000, 0x7F80], dtype=np.uint16)  # 1.0, -2.0, 0.0, inf
    if not contiguous:
        bits = np.stack([bits, np.zeros_like(bits)], axis=1)[:, 0]
    data = bits.view(numpy_dtype)
    param = ops.parameter([4], Type.bf16)
    model = Model([ops.convert(param, Type.f32)], [param])
    request = Core().compile_model(model, device).create_infer_request()

    result = request.infer({0: data} if as_dict else [data], share_inputs=share_inputs)

    assert np.array_equal(request.get_input_tensor(0).data.view(np.uint16), bits)
    assert np.array_equal(result[0], np.array([1.0, -2.0, 0.0, np.inf], dtype=np.float32))


@pytest.mark.parametrize("byte_order_dtype", [">u2", ">i2", ">f2"])
@pytest.mark.parametrize("share_inputs", [True, False])
def test_infer_bf16_input_from_16bit_array_keeps_raw_bits_any_byte_order(device, byte_order_dtype, share_inputs):
    bits = np.array([0x3F80, 0xC000, 0x0000, 0x7F80], dtype=np.uint16)  # 1.0, -2.0, 0.0, inf
    data = bits.view(np.dtype(byte_order_dtype).newbyteorder("=")).astype(byte_order_dtype)
    param = ops.parameter([4], Type.bf16)
    request = Core().compile_model(Model([param], [param]), device).create_infer_request()

    request.infer({0: data}, share_inputs=share_inputs)

    assert np.array_equal(request.get_input_tensor(0).data.view(np.uint16), bits)


@pytest.mark.parametrize("numpy_dtype", [np.int8, np.uint8, np.int32, np.int64, np.bool_])
@pytest.mark.parametrize("share_inputs", [True, False])
@pytest.mark.parametrize("as_dict", [True, False])
def test_infer_bf16_input_from_int_array(device, numpy_dtype, share_inputs, as_dict):
    param = ops.parameter([4], Type.bf16)
    model = Model([ops.convert(param, Type.f32)], [param])
    request = Core().compile_model(model, device).create_infer_request()
    # The values are exact in bf16, so the model must return them unchanged
    data = np.array([1, 0, 1, 1] if numpy_dtype == np.bool_ else [1, 2, 3, 0], dtype=numpy_dtype)

    result = request.infer({0: data} if as_dict else [data], share_inputs=share_inputs)

    assert np.array_equal(result[0], data.astype(np.float32))


@pytest.mark.parametrize("numpy_dtype", [np.int32, np.int64, np.uint8])
@pytest.mark.parametrize("layout", ["contiguous", "transposed", "strided"])
@pytest.mark.parametrize("share_inputs", [True, False])
def test_infer_bf16_input_from_2d_int_array(device, numpy_dtype, layout, share_inputs):
    base = np.arange(12, dtype=numpy_dtype).reshape(3, 4)
    if layout == "transposed":
        data = base.T  # shape (4, 3), Fortran order
    elif layout == "strided":
        data = np.arange(24, dtype=numpy_dtype).reshape(4, 6)[:, ::2]  # shape (4, 3), every other column
    else:
        data = base.T.copy()
    assert data.shape == (4, 3)
    assert data.flags["C_CONTIGUOUS"] == (layout == "contiguous")
    param = ops.parameter([4, 3], Type.bf16)
    model = Model([ops.convert(param, Type.f32)], [param])
    request = Core().compile_model(model, device).create_infer_request()

    result = request.infer({0: data}, share_inputs=share_inputs)

    # Small integers are exact in bf16, so the model must return them unchanged and in the same order
    assert np.array_equal(result[0], data.astype(np.float32))


@pytest.mark.parametrize("data", [
    np.array([257, 65535, -129, 2**24 + 1], dtype=np.int32),
    np.array([2**32 + 2**24 + 1, -(2**63), 2**62 + 2**40 + 1, -(2**40) - 3], dtype=np.int64),
    np.array([2**63 + 2**40 + 1, 2**64 - 1, 2**33 + 1, 0], dtype=np.uint64),
])
@pytest.mark.parametrize("share_inputs", [True, False])
def test_infer_bf16_input_from_int_array_rounds_like_constant(device, data, share_inputs):
    # Integers that are not exact in bf16 must get the same bits as OpenVINO's own integer -> bf16 conversion
    param = ops.parameter(list(data.shape), Type.bf16)
    request = Core().compile_model(Model([param], [param]), device).create_infer_request()

    request.infer([data], share_inputs=share_inputs)

    expected = ops.constant(data, dtype=Type.bf16).data.view(np.uint16)
    assert np.array_equal(request.get_input_tensor(0).data.view(np.uint16), expected)


@pytest.mark.parametrize("share_inputs", [True, False])
def test_infer_bf16_input_rounds_like_constant(device, share_inputs):
    # Values that need rounding must get the same bf16 bits as OpenVINO's own f32 -> bf16 conversion
    data = np.array([0x3F818000, 0x3F80C000, 0x3F808000, 0x3F80FFFF], dtype=np.uint32).view(np.float32)
    param = ops.parameter(list(data.shape), Type.bf16)
    request = Core().compile_model(Model([param], [param]), device).create_infer_request()

    request.infer([data], share_inputs=share_inputs)

    expected = ops.constant(data, dtype=Type.bf16).data.view(np.uint16)
    assert np.array_equal(request.get_input_tensor(0).data.view(np.uint16), expected)


@pytest.mark.parametrize("ov_type", [Type.f32, Type.f16, Type.i32, Type.u8])
@pytest.mark.parametrize("data", [[1, 2, 3, 4], [1.0, 2.0, 3.0, 4.0], [[1, 2], [3, 4]]])
@pytest.mark.parametrize("share_inputs", [True, False])
@pytest.mark.parametrize("call", ["single", "list", "dict", "compiled_model", "start_async"])
def test_infer_list_input_matches_input_type(device, ov_type, data, share_inputs, call):
    # A list of ints or floats is converted to the input's type, like a numpy array of another dtype
    shape = list(np.array(data).shape)
    # A list of inputs needs two inputs, a single-input model takes the list itself as its data
    params = [ops.parameter(shape, ov_type) for _ in range(2 if call == "list" else 1)]
    compiled_model = Core().compile_model(Model(params, params), device)
    request = compiled_model.create_infer_request()

    if call == "single":
        result = request.infer(data, share_inputs=share_inputs)
    elif call == "list":
        result = request.infer([data, data], share_inputs=share_inputs)
    elif call == "dict":
        result = request.infer({0: data}, share_inputs=share_inputs)
    elif call == "start_async":
        request.start_async({0: data}, share_inputs=share_inputs)
        request.wait()
        result = request.results
    else:
        result = compiled_model(data, share_inputs=share_inputs)

    expected = np.array(data).astype(ov_type.to_dtype())
    for index in range(len(params)):
        assert result[index].dtype == expected.dtype
        assert np.array_equal(result[index], expected)


@pytest.mark.parametrize("data", [[None, 1], ["1", "2"], [1, "2"]])
@pytest.mark.parametrize("share_inputs", [True, False])
def test_infer_non_numeric_list_input_raises(device, data, share_inputs):
    # Only lists of numbers are converted to a numeric input's type, anything else must not be cast silently
    param = ops.parameter([2], Type.f32)
    request = Core().compile_model(Model([param], [param]), device).create_infer_request()

    with pytest.raises(RuntimeError):
        request.infer({0: data}, share_inputs=share_inputs)


@pytest.mark.parametrize(("ov_type", "data"), [
    (Type.i32, [1.5, 2.5]),  # fractional values into an integer input
    (Type.u8, [300, -1]),  # out of range, would wrap
    (Type.i8, [128, 0]),
    (Type.i32, [2**31, 0]),
    (Type.boolean, [2, 0]),
    (Type.f16, [70000.0, 1.0]),  # overflows to inf
    (Type.f32, [1e40, 1.0]),
    (Type.u64, [-1, 0]),  # 64-bit wrap-around, invisible to an int64 <-> uint64 round trip
    (Type.i64, [2**63, 0]),  # saturates to INT64_MAX through float64
    (Type.i32, [np.array([2.0**31, 0.0], dtype=np.float32)]),  # numpy floats saturate to INT32_MAX
    (Type.u32, [np.float32(2.0**32), np.float32(0.0)]),
    (Type.i32, [np.array(2.0**31, dtype=np.float32), np.array(0.0, dtype=np.float32)]),  # 0-d arrays
])
@pytest.mark.parametrize("share_inputs", [True, False])
def test_infer_lossy_list_input_raises(device, ov_type, data, share_inputs):
    # A list is only converted when the values survive the cast, otherwise it fails as before
    param = ops.parameter(list(np.array(data).shape), ov_type)
    request = Core().compile_model(Model([param], [param]), device).create_infer_request()

    with pytest.raises(RuntimeError):
        request.infer({0: data}, share_inputs=share_inputs)


@pytest.mark.parametrize(("ov_type", "data", "expected"), [
    (Type.i32, [1.0, 2.0], [1, 2]),  # whole floats into an integer input
    (Type.u8, [0, 255], [0, 255]),
    (Type.i8, [127, -128], [127, -128]),
    (Type.boolean, [0, 1], [False, True]),
    (Type.u8, [True, False], [1, 0]),
    (Type.f32, [0.1, 2.5], np.array([0.1, 2.5], dtype=np.float32)),  # float inputs round like numpy
    (Type.f16, [0.1, 65504.0], np.array([0.1, 65504.0], dtype=np.float16)),
    (Type.i64, [2**63 - 1, -(2**63)], [2**63 - 1, -(2**63)]),
    pytest.param(Type.u64, [2**64 - 1, 0], [2**64 - 1, 0], marks=pytest.mark.xfail(
        reason="numpy makes float64 of this list, where 2**64 - 1 rounds to 2**64, so the range check rejects it")),
    (Type.i64, [np.uint64(2**63 - 1), np.uint64(1)], [2**63 - 1, 1]),  # integer arrays are range-checked exactly
    (Type.i32, [1, 2.0], [1, 2]),
    (Type.i64, [2**53 + 1, 1.0], [2**53 + 1, 1]),  # exact although float64 could not hold 2**53 + 1
    (Type.i64, [np.array([1, 2]), np.array([3, 4])], [[1, 2], [3, 4]]),  # list of arrays, worked on master
    (Type.i32, [(1, 2), (3, 4)], [[1, 2], [3, 4]]),  # list of tuples
])
@pytest.mark.parametrize("share_inputs", [True, False])
def test_infer_lossless_list_input_is_converted(device, ov_type, data, expected, share_inputs):
    param = ops.parameter(list(np.array(expected).shape), ov_type)
    request = Core().compile_model(Model([param], [param]), device).create_infer_request()

    result = request.infer({0: data}, share_inputs=share_inputs)

    assert np.array_equal(result[0], np.array(expected, dtype=ov_type.to_dtype()))


@pytest.mark.parametrize(("data", "expected"), [
    ([1, 2], [1.0, 2.0]),
    ([True, False], [1.0, 0.0]),
    ([0.5, -3.0], [0.5, -3.0]),
])
@pytest.mark.parametrize("share_inputs", [True, False])
def test_infer_list_input_into_bf16(device, data, expected, share_inputs):
    # Values exact in bf16, read back through a convert to f32
    param = ops.parameter([2], Type.bf16)
    request = Core().compile_model(Model([ops.convert(param, Type.f32)], [param]), device).create_infer_request()

    result = request.infer({0: data}, share_inputs=share_inputs)

    assert np.array_equal(result[0], np.array(expected, dtype=np.float32))


@pytest.mark.parametrize("data", [
    [1, 2],
    [0.5, -3.0],
    [3.4e38, 1.0],  # rounds to inf in bf16
    [np.float16(1.0), np.float16(2.0)],  # 2-byte values are raw bf16 bits, as in a 2-byte array
    [np.int16(16256), np.int16(16384)],
    [np.array([1.0, 2.0], dtype=np.float16), np.array([3.0, 4.0], dtype=np.float16)],
    [],
    [[], []],
])
@pytest.mark.parametrize("share_inputs", [True, False])
def test_infer_list_input_into_bf16_matches_array(device, data, share_inputs):
    # A list into a bf16 input gives the same bf16 bits as np.array(list)
    param = ops.parameter(list(np.array(data).shape), Type.bf16)
    request = Core().compile_model(Model([param], [param]), device).create_infer_request()

    request.infer({0: data}, share_inputs=share_inputs)
    from_list = request.get_input_tensor(0).data.view(np.uint16).copy()
    request.infer({0: np.array(data)}, share_inputs=share_inputs)
    from_array = request.get_input_tensor(0).data.view(np.uint16)

    assert np.array_equal(from_list, from_array)


@pytest.mark.parametrize(("ov_type", "data"), [
    (Type.i64, [[1, -2, 3], [-4, 5, -6]]),  # list type matches the input
    (Type.f32, [[1.5, -2.0, 3.0], [-4.0, 5.0, -6.0]]),  # list is converted to the input type
    (Type.bf16, [[1.5, -2.0, 3.0], [-4.0, 5.0, -6.0]]),
])
@pytest.mark.parametrize("key", [0, "x"])
@pytest.mark.parametrize("mode", ["infer", "infer_shared", "start_async", "infer_positional"])
def test_list_input_replaces_batched_input_tensors(device, ov_type, data, key, mode):
    # A list replaces inputs set with set_input_tensors: the list's tensor must be built
    # without reading the bound tensor, which get_tensor rejects for a batch of tensors.
    param = ops.parameter([2, 3], ov_type, name="x")
    param.set_layout(Layout("NC"))
    request = Core().compile_model(Model([ops.abs(param)], [param]), device).create_infer_request()
    request.set_input_tensors([Tensor(ov_type, [1, 3]), Tensor(ov_type, [1, 3])])

    if mode == "start_async":
        request.start_async({key: data})
        request.wait()
    elif mode == "infer_positional":
        request.infer([data])
    else:
        request.infer({key: data}, share_inputs=(mode == "infer_shared"))

    output = request.get_output_tensor().data
    if ov_type == Type.bf16:  # data holds raw bf16 bits, the upper half of a float32
        output = (output.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    assert np.array_equal(output.astype(np.float32), np.abs(np.array(data, dtype=np.float32)))


@pytest.mark.parametrize(("inputs", "error"), [
    ({0: [[1.5, 2.0, 3.0], [4.0, 5.0, 6.0]]}, RuntimeError),  # lossy list into a batched i32 input
    ({5: [[1, 2, 3], [4, 5, 6]]}, RuntimeError),  # no input 5, same error as for an array
])
def test_list_input_into_batched_input_tensors_raises(device, inputs, error):
    param = ops.parameter([2, 3], Type.i32, name="x")
    param.set_layout(Layout("NC"))
    request = Core().compile_model(Model([ops.abs(param)], [param]), device).create_infer_request()
    request.set_input_tensors([Tensor(Type.i32, [1, 3]), Tensor(Type.i32, [1, 3])])

    with pytest.raises(error):
        request.infer(inputs)


@pytest.mark.parametrize(("ov_type", "numpy_dtype"), [
    (Type.f32, np.float32),
    (Type.f64, np.float64),
    (Type.f16, np.float16),
    (Type.i8, np.int8),
    (Type.u8, np.uint8),
    (Type.i32, np.int32),
    (Type.i16, np.int16),
    (Type.u16, np.uint16),
    (Type.i64, np.int64),
])
@pytest.mark.parametrize("share_inputs", [True, False])
def test_infer_single_input(device, ov_type, numpy_dtype, share_inputs):
    _, request, tensor1, array1 = generate_abs_compiled_model_with_data(device, ov_type, numpy_dtype)

    request.infer(array1, share_inputs=share_inputs)
    assert np.array_equal(request.get_output_tensor().data, np.abs(array1))

    request.infer(tensor1, share_inputs=share_inputs)
    assert np.array_equal(request.get_output_tensor().data, np.abs(tensor1.data))


def test_get_compiled_model(device):
    core = Core()
    param = ops.parameter([10])
    data = np.random.rand((10))
    model = Model(ops.relu(param), [param])
    compiled_model_1 = core.compile_model(model, device)
    infer_request = compiled_model_1.create_infer_request()
    compiled_model_2 = infer_request.get_compiled_model()

    ref = infer_request.infer({0: data})
    test = compiled_model_2.create_infer_request().infer({0: data})

    assert isinstance(compiled_model_2, CompiledModel)
    assert np.allclose(ref[0], test[0])


@pytest.mark.parametrize("share_inputs", [True, False])
def test_get_results(device, share_inputs):
    core = Core()
    data = ops.parameter([10], np.float64)
    model = Model(ops.split(data, 0, 5), [data])
    compiled_model = core.compile_model(model, device)
    request = compiled_model.create_infer_request()
    inputs = [np.random.normal(size=list(compiled_model.input().shape))]
    results = request.infer(inputs, share_inputs=share_inputs)
    for output in compiled_model.outputs:
        assert np.array_equal(results[output], request.results[output])


@pytest.mark.skipif(
    os.environ.get("TEST_DEVICE") not in ["GPU"],
    reason="Device dependent test",
)
@pytest.mark.parametrize("share_inputs", [True, False])
def test_infer_float16(device, share_inputs):
    model = bytes(
        b"""<net name="add_model" version="10">
    <layers>
    <layer id="0" name="x" type="Parameter" version="opset1">
        <data element_type="f16" shape="2,2,2"/>
        <output>
            <port id="0" precision="FP16">
                <dim>2</dim>
                <dim>2</dim>
                <dim>2</dim>
            </port>
        </output>
    </layer>
    <layer id="1" name="y" type="Parameter" version="opset1">
        <data element_type="f16" shape="2,2,2"/>
        <output>
            <port id="0" precision="FP16">
                <dim>2</dim>
                <dim>2</dim>
                <dim>2</dim>
            </port>
        </output>
    </layer>
    <layer id="2" name="sum" type="Add" version="opset1">
        <input>
            <port id="0">
                <dim>2</dim>
                <dim>2</dim>
                <dim>2</dim>
            </port>
            <port id="1">
                <dim>2</dim>
                <dim>2</dim>
                <dim>2</dim>
            </port>
        </input>
        <output>
            <port id="2" precision="FP16">
                <dim>2</dim>
                <dim>2</dim>
                <dim>2</dim>
            </port>
        </output>
    </layer>
    <layer id="3" name="sum/sink_port_0" type="Result" version="opset1">
        <input>
            <port id="0">
                <dim>2</dim>
                <dim>2</dim>
                <dim>2</dim>
            </port>
        </input>
    </layer>
    </layers>
    <edges>
    <edge from-layer="0" from-port="0" to-layer="2" to-port="0"/>
    <edge from-layer="1" from-port="0" to-layer="2" to-port="1"/>
    <edge from-layer="2" from-port="2" to-layer="3" to-port="0"/>
    </edges>
</net>""")
    core = Core()
    model = core.read_model(model=model)
    ppp = PrePostProcessor(model)
    ppp.input(0).tensor().set_element_type(Type.f16)
    ppp.input(0).preprocess().convert_element_type(Type.f16)
    ppp.input(1).tensor().set_element_type(Type.f16)
    ppp.input(1).preprocess().convert_element_type(Type.f16)
    ppp.output(0).tensor().set_element_type(Type.f16)
    ppp.output(0).postprocess().convert_element_type(Type.f16)

    model = ppp.build()
    compiled_model = core.compile_model(model, device)
    input_data = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]).astype(np.float16)
    request = compiled_model.create_infer_request()
    outputs = request.infer({0: input_data, 1: input_data}, share_inputs=share_inputs)
    assert np.allclose(list(outputs.values()), list(request.results.values()))
    assert np.allclose(list(outputs.values()), input_data + input_data)


@pytest.mark.parametrize("share_inputs", [True, False])
def test_ports_as_inputs(device, share_inputs):
    input_shape = [2, 2]
    param_a = ops.parameter(input_shape, np.float32)
    param_b = ops.parameter(input_shape, np.float32)
    model = Model(ops.add(param_a, param_b), [param_a, param_b])

    core = Core()
    compiled_model = core.compile_model(model, device)
    request = compiled_model.create_infer_request()

    arr_1 = np.array([[1, 2], [3, 4]], dtype=np.float32)
    arr_2 = np.array([[3, 4], [1, 2]], dtype=np.float32)

    tensor1 = Tensor(arr_1)
    tensor2 = Tensor(arr_2)

    res = request.infer(
        {compiled_model.inputs[0]: tensor1, compiled_model.inputs[1]: tensor2},
        share_inputs=share_inputs,
    )
    assert np.array_equal(res[compiled_model.outputs[0]], tensor1.data + tensor2.data)

    res = request.infer(
        {request.model_inputs[0]: tensor1, request.model_inputs[1]: tensor2},
        share_inputs=share_inputs,
    )
    assert np.array_equal(res[request.model_outputs[0]], tensor1.data + tensor2.data)


@pytest.mark.parametrize("share_inputs", [True, False])
def test_inputs_dict_not_replaced(device, share_inputs):
    request, arr_1, arr_2 = create_simple_request_and_inputs(device)

    inputs = {0: arr_1, 1: arr_2}
    inputs_copy = deepcopy(inputs)

    res = request.infer(inputs, share_inputs=share_inputs)

    np.testing.assert_equal(inputs, inputs_copy)
    assert np.array_equal(res[request.model_outputs[0]], arr_1 + arr_2)


@pytest.mark.parametrize("share_inputs", [True, False])
def test_inputs_list_not_replaced(device, share_inputs):
    request, arr_1, arr_2 = create_simple_request_and_inputs(device)

    inputs = [arr_1, arr_2]
    inputs_copy = deepcopy(inputs)

    res = request.infer(inputs, share_inputs=share_inputs)

    assert np.array_equal(inputs, inputs_copy)
    assert np.array_equal(res[request.model_outputs[0]], arr_1 + arr_2)


@pytest.mark.parametrize("share_inputs", [True, False])
def test_inputs_tuple_not_replaced(device, share_inputs):
    request, arr_1, arr_2 = create_simple_request_and_inputs(device)

    inputs = (arr_1, arr_2)
    inputs_copy = deepcopy(inputs)

    res = request.infer(inputs, share_inputs=share_inputs)

    assert np.array_equal(inputs, inputs_copy)
    assert np.array_equal(res[request.model_outputs[0]], arr_1 + arr_2)


@pytest.mark.parametrize("share_inputs", [True, False])
def test_invalid_inputs(device, share_inputs):
    request, _, _ = create_simple_request_and_inputs(device)

    class InvalidInput():
        pass

    inputs = InvalidInput()

    with pytest.raises(TypeError) as e:
        request.infer(inputs, share_inputs=share_inputs)
    assert "Incompatible inputs of type:" in str(e.value)


def test_infer_dynamic_model(device):
    core = Core()

    param = ops.parameter(PartialShape([-1, -1]))
    model = Model(ops.relu(param), [param])
    compiled_model = core.compile_model(model, device)
    assert compiled_model.input().partial_shape.is_dynamic
    request = compiled_model.create_infer_request()

    shape1 = [1, 28]
    request.infer([np.random.normal(size=shape1)])
    assert request.get_input_tensor().shape == Shape(shape1)

    shape2 = [1, 32]
    request.infer([np.random.normal(size=shape2)])
    assert request.get_input_tensor().shape == Shape(shape2)

    shape3 = [1, 40]
    request.infer(np.random.normal(size=shape3))
    assert request.get_input_tensor().shape == Shape(shape3)


@pytest.mark.parametrize("share_inputs", [True, False])
def test_array_like_input_request(device, share_inputs):
    class ArrayLikeObject:
        # Array-like object accepted by np.array to test inputs similar to torch tensor and tf.Tensor
        def __init__(self, array) -> None:
            self.data = array

        def __array__(self, dtype=None, copy=None):
            return np.array(self.data)

    _, request, _, input_data = generate_abs_compiled_model_with_data(device, Type.f32, np.single)
    model_input_object = ArrayLikeObject(input_data.tolist())
    model_input_list = [ArrayLikeObject(input_data.tolist())]
    model_input_dict = {0: ArrayLikeObject(input_data.tolist())}

    # Test single array-like object in InferRequest().Infer()
    res_object = request.infer(model_input_object, share_inputs=share_inputs)
    assert np.array_equal(res_object[request.model_outputs[0]], np.abs(input_data))

    # Test list of array-like objects to use normalize_inputs()
    res_list = request.infer(model_input_list)
    assert np.array_equal(res_list[request.model_outputs[0]], np.abs(input_data))

    # Test dict of array-like objects to use normalize_inputs()
    res_dict = request.infer(model_input_dict)
    assert np.array_equal(res_dict[request.model_outputs[0]], np.abs(input_data))


def test_convert_infer_request(device):
    request, arr_1, arr_2 = create_simple_request_and_inputs(device)
    inputs = [arr_1, arr_2]

    res = request.infer(inputs)
    with pytest.raises(TypeError) as e:
        deepcopy(res)
    assert "Cannot deepcopy 'openvino.ConstOutput' object." in str(e)


@pytest.mark.parametrize("share_inputs", [True, False])
@pytest.mark.parametrize("input_data", [
    np.array(1.0, dtype=np.float32),
    np.array(1, dtype=np.int32),
    np.float32(1.0),
    np.int32(1.0),
    1.0,
    1,
])
def test_only_scalar_infer(device, share_inputs, input_data):
    core = Core()
    param = ops.parameter([], np.float32, name="data")
    relu = ops.relu(param, name="relu")
    model = Model([relu], [param], "scalar_model")

    compiled = core.compile_model(model=model, device_name=device)
    request = compiled.create_infer_request()

    res = request.infer(input_data, share_inputs=share_inputs)

    assert res[request.model_outputs[0]] == np.maximum(input_data, 0)

    input_tensor = request.get_input_tensor()
    if share_inputs and isinstance(input_data, np.ndarray) and input_data.dtype == input_tensor.data.dtype:
        assert np.shares_memory(input_data, input_tensor.data)
    else:
        assert not np.shares_memory(input_data, input_tensor.data)


@pytest.mark.parametrize("share_inputs", [True, False])
@pytest.mark.parametrize("input_data", [
    {0: np.array(1.0, dtype=np.float32), 1: np.array([1.0, 2.0], dtype=np.float32)},
    {0: np.array(1, dtype=np.int32), 1: np.array([1, 2], dtype=np.int32)},
    {0: np.float32(1.0), 1: np.array([1, 2], dtype=np.float32)},
    {0: np.int32(1.0), 1: np.array([1, 2], dtype=np.int32)},
    {0: 1.0, 1: np.array([1.0, 2.0], dtype=np.float32)},
    {0: 1, 1: np.array([1.0, 2.0], dtype=np.int32)},
])
def test_mixed_scalar_infer(device, share_inputs, input_data):
    core = Core()
    param0 = ops.parameter([], np.float32, name="data0")
    param1 = ops.parameter([2], np.float32, name="data1")
    add = ops.add(param0, param1, name="add")
    model = Model([add], [param0, param1], "mixed_model")

    compiled = core.compile_model(model=model, device_name=device)
    request = compiled.create_infer_request()

    res = request.infer(input_data, share_inputs=share_inputs)

    assert np.allclose(res[request.model_outputs[0]], np.add(input_data[0], input_data[1]))

    input_tensor0 = request.get_input_tensor(0)
    input_tensor1 = request.get_input_tensor(1)

    if share_inputs:
        if isinstance(input_data[0], np.ndarray) and input_data[0].dtype == input_tensor0.data.dtype:
            assert np.shares_memory(input_data[0], input_tensor0.data)
        else:
            assert not np.shares_memory(input_data[0], input_tensor0.data)
        if isinstance(input_data[1], np.ndarray) and input_data[1].dtype == input_tensor1.data.dtype:
            assert np.shares_memory(input_data[1], input_tensor1.data)
        else:
            assert not np.shares_memory(input_data[1], input_tensor1.data)
    else:
        assert not np.shares_memory(input_data[0], input_tensor0.data)
        assert not np.shares_memory(input_data[1], input_tensor1.data)


@pytest.mark.parametrize("share_inputs", [True, False])
@pytest.mark.parametrize("input_data", [
    {0: np.array(1.0, dtype=np.float32), 1: np.array([3.0], dtype=np.float32)},
    {0: np.array(1.0, dtype=np.float32), 1: np.array([3.0, 3.0, 3.0], dtype=np.float32)},
])
def test_mixed_dynamic_infer(device, share_inputs, input_data):
    core = Core()
    param0 = ops.parameter([], np.float32, name="data0")
    param1 = ops.parameter(["?"], np.float32, name="data1")
    add = ops.add(param0, param1, name="add")
    model = Model([add], [param0, param1], "mixed_model")

    compiled = core.compile_model(model=model, device_name=device)
    request = compiled.create_infer_request()

    res = request.infer(input_data, share_inputs=share_inputs)

    assert np.allclose(res[request.model_outputs[0]], np.add(input_data[0], input_data[1]))

    input_tensor0 = request.get_input_tensor(0)
    input_tensor1 = request.get_input_tensor(1)

    if share_inputs:
        if isinstance(input_data[0], np.ndarray) and input_data[0].dtype == input_tensor0.data.dtype:
            assert np.shares_memory(input_data[0], input_tensor0.data)
        else:
            assert not np.shares_memory(input_data[0], input_tensor0.data)
        if isinstance(input_data[1], np.ndarray) and input_data[1].dtype == input_tensor1.data.dtype:
            assert np.shares_memory(input_data[1], input_tensor1.data)
        else:
            assert not np.shares_memory(input_data[1], input_tensor1.data)
    else:
        assert not np.shares_memory(input_data[0], input_tensor0.data)
        assert not np.shares_memory(input_data[1], input_tensor1.data)


@pytest.mark.parametrize("share_inputs", [True, False])
@pytest.mark.parametrize(("input_data", "change_flags"), [
    ({0: np.frombuffer(b"\x01\x02\x03\x04", np.uint8)}, False),
    ({0: np.array([1, 2, 3, 4], dtype=np.uint8)}, True),
])
def test_not_writable_inputs_infer(device, share_inputs, input_data, change_flags):
    if change_flags is True:
        input_data[0].setflags(write=0)
    # identity model
    input_shape = [4]
    param_node = ops.parameter(input_shape, np.uint8, name="data0")
    core = Core()
    model = Model(param_node, [param_node])
    compiled = core.compile_model(model, "CPU")

    results = compiled(input_data, share_inputs=share_inputs)

    assert np.array_equal(results[0], input_data[0])

    request = compiled.create_infer_request()
    results = request.infer(input_data, share_inputs=share_inputs)

    assert np.array_equal(results[0], input_data[0])

    input_tensor = request.get_input_tensor(0)

    # Not writable inputs should always be copied.
    assert not np.shares_memory(input_data[0], input_tensor.data)


@pytest.mark.parametrize("share_inputs", [True, False])
@pytest.mark.parametrize("share_outputs", [True, False])
@pytest.mark.parametrize("is_positional", [True, False])
def test_compiled_model_share_memory(device, share_inputs, share_outputs, is_positional):
    compiled, _, _, input_data = generate_abs_compiled_model_with_data(device, Type.f32, np.float32)

    if is_positional:
        results = compiled(input_data, share_inputs=share_inputs, share_outputs=share_outputs)
    else:
        results = compiled(input_data, share_inputs, share_outputs)

    assert np.array_equal(results[0], np.abs(input_data))

    in_tensor_shares = np.shares_memory(compiled._infer_request.get_input_tensor(0).data, input_data)
    if share_inputs:
        assert in_tensor_shares
    else:
        assert not in_tensor_shares

    out_tensor_shares = np.shares_memory(compiled._infer_request.get_output_tensor(0).data, results[0])
    if share_outputs:
        assert out_tensor_shares
        assert results[0].flags["OWNDATA"] is False
    else:
        assert not out_tensor_shares
        assert results[0].flags["OWNDATA"] is True


@pytest.mark.parametrize("share_inputs", [True, False])
@pytest.mark.parametrize("share_outputs", [True, False])
@pytest.mark.parametrize("is_positional", [True, False])
def test_infer_request_share_memory(device, share_inputs, share_outputs, is_positional):
    _, request, _, input_data = generate_abs_compiled_model_with_data(device, Type.f32, np.float32)

    if is_positional:
        results = request.infer(input_data, share_inputs=share_inputs, share_outputs=share_outputs)
    else:
        results = request.infer(input_data, share_inputs, share_outputs)

    assert np.array_equal(results[0], np.abs(input_data))

    in_tensor_shares = np.shares_memory(request.get_input_tensor(0).data, input_data)

    if share_inputs:
        assert in_tensor_shares
    else:
        assert not in_tensor_shares

    out_tensor_shares = np.shares_memory(request.get_output_tensor(0).data, results[0])
    if share_outputs:
        assert out_tensor_shares
        assert results[0].flags["OWNDATA"] is False
    else:
        assert not out_tensor_shares
        assert results[0].flags["OWNDATA"] is True


def test_output_result_to_input():
    def create_model_1():
        param1 = ops.parameter(Shape([1, 1]), Type.i32)
        param1.set_friendly_name("input_1")
        add = ops.add(param1, ops.constant([1], Type.i32))
        add1 = ops.add(param1, ops.constant([[5]], Type.i32))
        model = Model([add, add1], [param1])
        model.output(0).tensor.set_names({"output_1_1"})
        model.output(1).tensor.set_names({"outputs_1_2"})
        return model

    def create_model_2():
        param1 = ops.parameter(Shape([1, 1]), Type.i32)
        param1.set_friendly_name("output_1_1")
        param2 = ops.parameter(Shape([1, 1]), Type.i32)
        param2.set_friendly_name("outputs_1_2")

        add = ops.add(param1, param2)
        model = Model([add], [param1, param2])
        model.output(0).tensor.set_names({"output_2_1"})
        return model

    model_1 = create_model_1()
    model_2 = create_model_2()
    compiled_1, compiled_2 = compile_model(model_1), compile_model(model_2)
    input_data = np.array([[1]])
    result_1 = compiled_1(input_data, share_inputs=False)
    with does_not_raise():
        result_2 = compiled_2(result_1, share_inputs=False)
    assert np.array_equal(result_2[0], [[8]])


def test_infer_request_tensors_prop(device):
    compiled_model = generate_add_compiled_model(device, input_shape=[2, 2])
    request = compiled_model.create_infer_request()
    inputs = request.input_tensors
    outputs = request.output_tensors

    assert len(inputs) == 2
    for input_tensor in inputs:
        assert input_tensor.get_shape() == Shape([2, 2])
        assert input_tensor.get_element_type() == Type.f32
    assert inputs[0].shape == Shape([2, 2])
    assert isinstance(inputs, list)
    assert isinstance(outputs, list)
    assert str(inputs) == "[<Tensor: shape[2,2] type: f32>, <Tensor: shape[2,2] type: f32>]"
    assert str(outputs) == "[<Tensor: shape[2,2] type: f32>]"  # Check representation
