// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common.hpp"

#include <bit>
#include <unordered_map>

#include "Python.h"
#include "openvino/core/except.hpp"
#include "openvino/util/common_util.hpp"
#include "pyopenvino/core/remote_tensor.hpp"
#include "pyopenvino/utils/utils.hpp"

#define C_CONTIGUOUS py::detail::npy_api::constants::NPY_ARRAY_C_CONTIGUOUS_

namespace Common {

namespace type_helpers {

const std::map<ov::element::Type, py::dtype>& ov_type_to_dtype() {
    static const std::map<ov::element::Type, py::dtype> ov_type_to_dtype_mapping = {
        {ov::element::f16, py::dtype("float16")},  {ov::element::bf16, py::dtype("float16")},
        {ov::element::f32, py::dtype("float32")},  {ov::element::f64, py::dtype("float64")},
        {ov::element::i8, py::dtype("int8")},      {ov::element::i16, py::dtype("int16")},
        {ov::element::i32, py::dtype("int32")},    {ov::element::i64, py::dtype("int64")},
        {ov::element::u8, py::dtype("uint8")},     {ov::element::u16, py::dtype("uint16")},
        {ov::element::u32, py::dtype("uint32")},   {ov::element::u64, py::dtype("uint64")},
        {ov::element::boolean, py::dtype("bool")}, {ov::element::u1, py::dtype("uint8")},
        {ov::element::u2, py::dtype("uint8")},     {ov::element::u3, py::dtype("uint8")},
        {ov::element::u4, py::dtype("uint8")},     {ov::element::u6, py::dtype("uint8")},
        {ov::element::nf4, py::dtype("uint8")},    {ov::element::nf4, py::dtype("uint8")},
        {ov::element::i4, py::dtype("int8")},      {ov::element::f8e4m3, py::dtype("uint8")},
        {ov::element::f8e5m2, py::dtype("uint8")}, {ov::element::string, py::dtype("bytes_")},
        {ov::element::f4e2m1, py::dtype("uint8")}, {ov::element::f8e8m0, py::dtype("uint8")},
    };
    return ov_type_to_dtype_mapping;
}

py::dtype get_dtype(const ov::element::Type& ov_type) {
    return ov_type_to_dtype().at(ov_type);
}

std::map<int, ov::element::Type> init_num_to_ov_type() {
    static const std::map<std::string, ov::element::Type> str_to_type_mapping = {
        {"float16", ov::element::f16},
        {"float32", ov::element::f32},
        {"float64", ov::element::f64},
        {"int8", ov::element::i8},
        {"int16", ov::element::i16},
        {"int32", ov::element::i32},
        {"int64", ov::element::i64},
        {"uint8", ov::element::u8},
        {"uint16", ov::element::u16},
        {"uint32", ov::element::u32},
        {"uint64", ov::element::u64},
        {"bool", ov::element::boolean},
        {"bytes_", ov::element::string},
        {"str_", ov::element::string},
        {"bytes", ov::element::string},
        {"str", ov::element::string},
    };

    std::map<int, ov::element::Type> int_to_type_mapping;

    for (const auto& e : str_to_type_mapping) {
        int_to_type_mapping[py::dtype(e.first).num()] = e.second;
    }

    return int_to_type_mapping;
}

const std::map<int, ov::element::Type>& dtype_num_to_ov_type() {
    static const std::map<int, ov::element::Type> dtype_to_ov_type_mapping = init_num_to_ov_type();
    return dtype_to_ov_type_mapping;
}

ov::element::Type get_ov_type(const py::array& array) {
    auto dtype = array.dtype();
    return get_ov_type(dtype);
}

ov::element::Type get_ov_type(py::dtype& dtype) {
    // More about character codes:
    // https://numpy.org/doc/stable/reference/arrays.scalars.html
    char ctype = dtype.kind();
    if (ctype == 'U' || ctype == 'S') {
        return ov::element::string;
    }
    const auto dtype_map = dtype_num_to_ov_type();
    auto ov_type_it = dtype_map.find(dtype.num());
    OPENVINO_ASSERT(ov_type_it != dtype_map.end(), "Unsupported data type: ", dtype);
    return ov_type_it->second;
}

};  // namespace type_helpers

namespace containers {
const TensorIndexMap cast_to_tensor_index_map(const py::dict& inputs) {
    TensorIndexMap result_map;
    for (auto&& input : inputs) {
        int idx;
        if (py::isinstance<py::int_>(input.first)) {
            idx = input.first.cast<int>();
        } else {
            throw py::type_error("incompatible function arguments!");
        }
        if (py::isinstance<ov::Tensor>(input.second)) {
            auto tensor = Common::cast_to_tensor(input.second);
            result_map[idx] = tensor;
        } else {
            OPENVINO_THROW("Unable to cast tensor " + std::to_string(idx) + "!");
        }
    }
    return result_map;
}
};  // namespace containers

namespace string_helpers {

namespace {
const char* find_last_not_null(const char* str, size_t length) {
    return std::find_if(std::make_reverse_iterator(str + length),
                        std::make_reverse_iterator(str),
                        [](const auto& c) {
                            return c != '\0';
                        })
        .base();
}
}  // namespace

py::array bytes_array_from_tensor(ov::Tensor&& t) {
    if (t.get_element_type() != ov::element::string) {
        OPENVINO_THROW("Tensor's type must be a string!");
    }
    if (t.get_size() == 0) {
        return py::array(py::dtype("S1"), t.get_shape());
    }
    auto data = t.data<std::string>();

    size_t max_stride = 1;
    for (size_t i = 0; i < t.get_size(); ++i) {
        max_stride = std::max(max_stride, data[i].length());
    }
    auto dtype = py::dtype("|S" + std::to_string(max_stride));

    // Adjusting strides to follow the numpy convention:
    const auto py_array_strides = [&t, &max_stride] {
        auto new_strides = t.get_strides();
        if (!new_strides.empty()) {
            const auto& element_stride = new_strides.back();
            for (auto&& stride : new_strides) {
                stride = (stride / element_stride) * max_stride;
            }
        }
        return new_strides;
    };

    // Create an empty array and populate it with utf-8 encoded strings:
    auto array = py::array(dtype, t.get_shape(), py_array_strides());
    auto ptr = static_cast<char*>(array.mutable_data());
    for (size_t i = 0; i < t.get_size(); ++i) {
        const auto length = data[i].length();
        ptr = std::copy_n(data[i].begin(), length, ptr);
        ptr = std::fill_n(ptr, max_stride - length, '\0');
    }
    return array;
}

py::array string_array_from_tensor(ov::Tensor&& t) {
    if (t.get_element_type() != ov::element::string) {
        OPENVINO_THROW("Tensor's type must be a string!");
    }
    if (t.get_size() == 0) {
        return py::array(py::dtype("U1"), t.get_shape());
    }
    // Approach that is compact and faster than np.char.decode(tensor.data):
    auto data = t.data<std::string>();
    py::list _list;
    for (size_t i = 0; i < t.get_size(); ++i) {
        PyObject* _unicode_obj = PyUnicode_DecodeUTF8(&data[i][0], data[i].length(), "replace");
        _list.append(_unicode_obj);
        Py_XDECREF(_unicode_obj);
    }
    // Adjusting shape to follow the numpy convention:
    py::array array(_list);
    array.resize(t.get_shape());
    return array;
}

void fill_tensor_from_bytes(ov::Tensor& tensor, py::array& array) {
    if (tensor.get_size() != static_cast<size_t>(array.size())) {
        OPENVINO_THROW("Passed array must have the same size (number of elements) as the Tensor!");
    }
    py::buffer_info buf = array.request();
    auto data = tensor.data<std::string>();
    for (size_t i = 0; i < tensor.get_size(); ++i) {
        const char* ptr = reinterpret_cast<const char*>(buf.ptr) + (i * buf.itemsize);
        auto first_not_null = find_last_not_null(ptr, buf.itemsize);
        data[i] = std::string(ptr, first_not_null);
    }
}

void fill_tensor_from_strings(ov::Tensor& tensor, py::array& array) {
    if (tensor.get_size() != static_cast<size_t>(array.size())) {
        OPENVINO_THROW("Passed array must have the same size (number of elements) as the Tensor!");
    }

    const py::buffer_info buf = array.request();
    auto data = tensor.data<std::string>();

    for (auto a_first = reinterpret_cast<const uint8_t*>(buf.ptr), a_last = a_first + array.nbytes(); a_first < a_last;
         a_first += array.itemsize(), ++data) {
        // TODO: check other unicode kinds? 2BYTE and 1BYTE?
        auto unicode_obj = py::reinterpret_steal<py::object>(
            PyUnicode_FromKindAndData(PyUnicode_4BYTE_KIND, a_first, array.itemsize() / 4));
        if (!unicode_obj) {
            throw py::error_already_set();
        }

        Py_ssize_t utf8_size = 0;
        const auto utf8_str = PyUnicode_AsUTF8AndSize(unicode_obj.ptr(), &utf8_size);
        // Strings which cannot be encoded to UTF-8 (e.g. lone surrogates) raise UnicodeEncodeError.
        if (!utf8_str) {
            throw py::error_already_set();
        }

        *data = std::string(utf8_str, find_last_not_null(utf8_str, utf8_size));
    }
}

void fill_string_tensor_data(ov::Tensor& tensor, py::array& array) {
    // More about character codes:
    // https://numpy.org/doc/stable/reference/arrays.scalars.html
    if (array.dtype().kind() == 'S') {
        fill_tensor_from_bytes(tensor, array);
    } else if (array.dtype().kind() == 'U') {
        fill_tensor_from_strings(tensor, array);
    } else {
        OPENVINO_THROW("Unknown string kind passed to fill the Tensor's data!");
    }
}

};  // namespace string_helpers

namespace array_helpers {

bool is_contiguous(const py::array& array) {
    return C_CONTIGUOUS == (array.flags() & C_CONTIGUOUS);
}

// Returns true if the array's byte order differs from host endianness.
bool is_non_native_endian(const py::array& array) {
    const char bo = array.dtype().byteorder();
    if (bo == '|' || bo == '=') {
        return false;
    }
    if constexpr (std::endian::native == std::endian::little) {
        return bo == '>';
    } else if constexpr (std::endian::native == std::endian::big) {
        return bo == '<';
    } else {
        return true;
    }
}

std::vector<size_t> get_shape(const py::array& array) {
    return std::vector<size_t>(array.shape(), array.shape() + array.ndim());
}

std::vector<size_t> get_strides(const py::array& array) {
    return std::vector<size_t>(array.strides(), array.strides() + array.ndim());
}

py::array as_contiguous(py::array& array, ov::element::Type type) {
    switch (type) {
    // floating
    case ov::element::f64:
        return array.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
    case ov::element::f32:
        return array.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
    // signed
    case ov::element::i64:
        return array.cast<py::array_t<int64_t, py::array::c_style | py::array::forcecast>>();
    case ov::element::i32:
        return array.cast<py::array_t<int32_t, py::array::c_style | py::array::forcecast>>();
    case ov::element::i16:
        return array.cast<py::array_t<int16_t, py::array::c_style | py::array::forcecast>>();
    case ov::element::i8:
        return array.cast<py::array_t<int8_t, py::array::c_style | py::array::forcecast>>();
    // unsigned
    case ov::element::u64:
        return array.cast<py::array_t<uint64_t, py::array::c_style | py::array::forcecast>>();
    case ov::element::u32:
        return array.cast<py::array_t<uint32_t, py::array::c_style | py::array::forcecast>>();
    case ov::element::u16:
        return array.cast<py::array_t<uint16_t, py::array::c_style | py::array::forcecast>>();
    case ov::element::u8:
        return array.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
    // other
    case ov::element::boolean:
        return array.cast<py::array_t<bool, py::array::c_style | py::array::forcecast>>();
    case ov::element::u1:
        return array.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
    case ov::element::u2:
        return array.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
    case ov::element::u3:
        return array.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
    case ov::element::u6:
        return array.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
    // need to create a view on array to cast it correctly
    case ov::element::f16:
    case ov::element::bf16: {
        const char* view_dtype =
            is_non_native_endian(array) ? (array.dtype().byteorder() == '>' ? ">i2" : "<i2") : "int16";
        return array.view(view_dtype).cast<py::array_t<int16_t, py::array::c_style | py::array::forcecast>>();
    }
    // fixed-width strings keep their numpy dtype
    case ov::element::string: {
        py::array result = py::array::ensure(array, py::array::c_style);
        OPENVINO_ASSERT(result, "Failed to ensure a contiguous NumPy array for string tensor.");
        return result;
    }
    default:
        OPENVINO_THROW("Tensor cannot be created as contiguous!");
    }
}

py::array array_from_tensor(ov::Tensor&& t, bool is_shared) {
    // Special case for string data type.
    if (t.get_element_type() == ov::element::string) {
        PyErr_WarnEx(PyExc_RuntimeWarning,
                     "Data of string type will be copied! Please use dedicated properties "
                     "`str_data` and `bytes_data` to avoid confusion while accessing "
                     "Tensor's contents.",
                     1);
        return string_helpers::bytes_array_from_tensor(std::move(t));
    }
    // Get actual dtype from OpenVINO type:
    const auto ov_type = t.get_element_type();
    const auto dtype = Common::type_helpers::get_dtype(ov_type);
    const auto is_sub_byte = ov_type.bitwidth() < Common::values::min_bitwidth;

    ov::Shape shape;
    ov::Strides strides;
    if (is_sub_byte && t.is_continuous()) {
        shape = {t.get_byte_size()};
        strides = {1};
    } else {
        // get_strides() throws unless has_byte_strides is true - safe here: either not
        // sub-byte, or sub-byte with a representable (non-continuous) layout
        shape = t.get_shape();
        strides = t.get_strides();
        if (is_sub_byte) {
            // numpy has no sub-byte itemsize - last dim becomes its packed byte count
            shape.back() = shape.back() * ov_type.bitwidth() / Common::values::min_bitwidth;
        }
    }

    return is_shared ? py::array(dtype, shape, strides, t.data(), py::cast(t))
                     : py::array(dtype, shape, strides, t.data());
}

py::array array_from_constant_copy(ov::op::v0::Constant&& c) {
    const auto& ov_type = c.get_element_type();
    const auto dtype = Common::type_helpers::get_dtype(ov_type);
    if (ov_type.bitwidth() < Common::values::min_bitwidth) {
        return py::array(dtype, c.get_byte_size(), c.get_data_ptr());
    }
    return py::array(dtype, c.get_shape(), constant_helpers::_get_strides(c), c.get_data_ptr());
}

py::array array_from_constant_copy(ov::op::v0::Constant&& c, py::dtype& dst_dtype) {
    // floating
    if (dst_dtype.is(py::dtype("float64"))) {
        return array_helpers::array_from_constant_cast<double>(std::forward<ov::op::v0::Constant>(c), dst_dtype);
    } else if (dst_dtype.is(py::dtype("float32"))) {
        return array_helpers::array_from_constant_cast<float>(std::forward<ov::op::v0::Constant>(c), dst_dtype);
    } else if (dst_dtype.is(py::dtype("float16"))) {
        return array_helpers::array_from_constant_cast<ov::float16>(std::forward<ov::op::v0::Constant>(c), dst_dtype);
    }
    // signed
    else if (dst_dtype.is(py::dtype("int64"))) {
        return array_helpers::array_from_constant_cast<int64_t>(std::forward<ov::op::v0::Constant>(c), dst_dtype);
    } else if (dst_dtype.is(py::dtype("int32"))) {
        return array_helpers::array_from_constant_cast<int32_t>(std::forward<ov::op::v0::Constant>(c), dst_dtype);
    } else if (dst_dtype.is(py::dtype("int16"))) {
        return array_helpers::array_from_constant_cast<int16_t>(std::forward<ov::op::v0::Constant>(c), dst_dtype);
    } else if (dst_dtype.is(py::dtype("int8"))) {
        return array_helpers::array_from_constant_cast<int8_t>(std::forward<ov::op::v0::Constant>(c), dst_dtype);
    }
    // unsigned
    else if (dst_dtype.is(py::dtype("uint64"))) {
        return array_helpers::array_from_constant_cast<uint64_t>(std::forward<ov::op::v0::Constant>(c), dst_dtype);
    } else if (dst_dtype.is(py::dtype("uint32"))) {
        return array_helpers::array_from_constant_cast<uint32_t>(std::forward<ov::op::v0::Constant>(c), dst_dtype);
    } else if (dst_dtype.is(py::dtype("uint16"))) {
        return array_helpers::array_from_constant_cast<uint16_t>(std::forward<ov::op::v0::Constant>(c), dst_dtype);
    } else if (dst_dtype.is(py::dtype("uint8"))) {
        return array_helpers::array_from_constant_cast<uint8_t>(std::forward<ov::op::v0::Constant>(c), dst_dtype);
    }
    // other
    else if (dst_dtype.is(py::dtype("bool"))) {
        const auto& ov_type = c.get_element_type();
        switch (ov_type) {
        case ov::element::f32:
            return array_helpers::array_from_constant_cast_bool<float>(std::forward<ov::op::v0::Constant>(c),
                                                                       dst_dtype);
        case ov::element::f64:
            return array_helpers::array_from_constant_cast_bool<double>(std::forward<ov::op::v0::Constant>(c),
                                                                        dst_dtype);
        case ov::element::f16:
            return array_helpers::array_from_constant_cast_bool<ov::float16>(std::forward<ov::op::v0::Constant>(c),
                                                                             dst_dtype);
        default:
            return array_helpers::array_from_constant_cast<ov::fundamental_type_for<ov::element::boolean>>(
                std::forward<ov::op::v0::Constant>(c),
                dst_dtype);
        }
    } else {
        OPENVINO_THROW("Constant cannot be casted to specified dtype!");
    }
}

py::array array_from_constant_view(ov::op::v0::Constant&& c) {
    const auto& ov_type = c.get_element_type();
    const auto dtype = Common::type_helpers::get_dtype(ov_type);
    py::array data;
    if (ov_type.bitwidth() < Common::values::min_bitwidth) {
        data = py::array(dtype, c.get_byte_size(), c.get_data_ptr(), py::cast(c));
    } else {
        data = py::array(dtype, c.get_shape(), constant_helpers::_get_strides(c), c.get_data_ptr(), py::cast(c));
    }
    data.attr("flags").attr("writeable") = false;
    return data;
}

};  // namespace array_helpers

namespace constant_helpers {

std::vector<size_t> _get_byte_strides(const ov::Shape& s, const size_t element_byte_size) {
    auto byte_strides = ov::row_major_strides(s);
    for (auto&& stride : byte_strides) {
        stride *= element_byte_size;
    }
    return byte_strides;
}

std::vector<size_t> _get_strides(const ov::op::v0::Constant& self) {
    using namespace ov::element;
    switch (self.get_element_type()) {
    case i4:
    case u1:
    case u2:
    case u3:
    case u4:
    case u6:
    case nf4:
    case f4e2m1:
        return _get_byte_strides(self.get_shape(), 8);
    default:
        return self.get_strides();
    }
}

std::shared_ptr<ov::SharedBuffer<py::array>> get_shared_memory(py::array& array) {
    // Check if passed array has C-style contiguous memory layout.
    // If memory is going to be shared it needs to be contiguous before passing to the constructor.
    // If ndim is equal to 0, creates scalar Constant.
    // If size is equal to 0, creates empty Constant.
    if (array_helpers::is_non_native_endian(array)) {
        OPENVINO_THROW(
            "SHARED MEMORY MODE FOR THIS CONSTANT IS NOT APPLICABLE! Passed numpy array must have native byte order.");
    }
    if (array_helpers::is_contiguous(array)) {
        auto buffer = new ov::SharedBuffer<py::array>(
            static_cast<char*>((array.ndim() == 0 || array.size() == 0) ? array.mutable_data() : array.mutable_data(0)),
            array.ndim() == 0 ? array.itemsize() : array.nbytes(),
            array);
        std::shared_ptr<ov::SharedBuffer<py::array>> memory(buffer, [](ov::SharedBuffer<py::array>* buffer) {
            py::gil_scoped_acquire acquire;
            delete buffer;
        });
        return memory;
    }
    // If passed array is not C-style, throw an error.
    OPENVINO_THROW("SHARED MEMORY MODE FOR THIS CONSTANT IS NOT APPLICABLE! Passed numpy array must be C contiguous.");
}

};  // namespace constant_helpers

template <>
ov::op::v0::Constant create_copied(py::array& array) {
    // Take the type before conversion, as_contiguous may return a view with a different dtype (e.g. f16 as int16).
    const auto type = type_helpers::get_ov_type(array);
    // Do not copy data from the array, only return empty tensor based on type.
    if (array.size() == 0) {
        return ov::op::v0::Constant(type, array_helpers::get_shape(array));
    }
    // Convert to C-contiguous native-endian array before copying raw bytes.
    if (!array_helpers::is_contiguous(array) || array_helpers::is_non_native_endian(array)) {
        array = array_helpers::as_contiguous(array, type);
    }
    // Special case with string data type of kind "S"(bytes_) or "U"(str_).
    // Numpy stores fixed-width characters, so they have to be converted to std::string elements first.
    if (type == ov::element::string) {
        auto tensor = ov::Tensor(ov::element::string, array_helpers::get_shape(array));
        string_helpers::fill_string_tensor_data(tensor, array);
        return ov::op::v0::Constant(tensor);
    }
    // Create actual Constant and a constructor is copying data.
    // If ndim is equal to 0, creates scalar Constant.
    // If size is equal to 0, creates empty Constant.
    return ov::op::v0::Constant(type,
                                array_helpers::get_shape(array),
                                array.ndim() == 0 ? array.data() : array.data(0));
}

template <>
ov::op::v0::Constant create_copied(ov::Tensor& tensor) {
    // Create actual Constant and a constructor is copying data.
    return ov::op::v0::Constant(tensor.get_element_type(), tensor.get_shape(), const_cast<void*>(tensor.data()));
}

template <>
ov::op::v0::Constant create_shared(py::array& array) {
    OPENVINO_ASSERT(type_helpers::get_ov_type(array) != ov::element::string,
                    "SHARED MEMORY MODE FOR THIS CONSTANT IS NOT APPLICABLE! String types can be only copied.");
    return ov::op::v0::Constant(type_helpers::get_ov_type(array),
                                array_helpers::get_shape(array),
                                constant_helpers::get_shared_memory(array));
}

template <>
ov::op::v0::Constant create_shared(ov::Tensor& tensor) {
    return ov::op::v0::Constant(tensor);
}

template <>
ov::Tensor create_copied(py::array& array) {
    // Create actual Tensor.
    auto tensor = ov::Tensor(type_helpers::get_ov_type(array), array_helpers::get_shape(array));
    // If size of an array is equal to 0, the array is empty.
    // Alternative could be `array.nbytes()`.
    // Do not copy data from it, only return empty tensor based on type.
    if (array.size() == 0) {
        return tensor;
    }
    // Convert to C-contiguous native-endian array before copying raw bytes.
    if (!array_helpers::is_contiguous(array) || array_helpers::is_non_native_endian(array)) {
        array = array_helpers::as_contiguous(array, type_helpers::get_ov_type(array));
    }
    // Special case with string data type of kind "S"(bytes_) or "U"(str_).
    // pass through check for other string types like bytes and str.
    if (type_helpers::get_ov_type(array) == ov::element::string) {
        string_helpers::fill_string_tensor_data(tensor, array);
        return tensor;
    }
    // If ndim of py::array is 0, array is a numpy scalar. That results in size to be equal to 0.
    std::memcpy(tensor.data(),
                array.ndim() == 0 ? array.data() : array.data(0),
                array.ndim() == 0 ? array.itemsize() : array.nbytes());
    return tensor;
}

template <>
ov::Tensor create_shared(py::array& array) {
    if (type_helpers::get_ov_type(array) == ov::element::string) {
        OPENVINO_THROW("SHARED MEMORY MODE FOR THIS TENSOR IS NOT APPLICABLE! String types can be only copied.");
    }
    if (array_helpers::is_non_native_endian(array)) {
        OPENVINO_THROW(
            "SHARED MEMORY MODE FOR THIS TENSOR IS NOT APPLICABLE! Passed numpy array must have native byte order.");
    }
    // Check if passed array has C-style contiguous memory layout.
    // If memory is going to be shared it needs to be contiguous before passing to the constructor.
    if (array_helpers::is_contiguous(array)) {
        // If ndim of py::array is 0, array is a numpy scalar.
        // If size of an array is equal to 0, the array is empty.
        return ov::Tensor(type_helpers::get_ov_type(array),
                          array_helpers::get_shape(array),
                          (array.ndim() == 0 || array.size() == 0) ? array.mutable_data() : array.mutable_data(0));
    }
    // If passed array is not C-style, throw an error.
    OPENVINO_THROW("SHARED MEMORY MODE FOR THIS TENSOR IS NOT APPLICABLE! Passed numpy array must be C contiguous.");
}

ov::Tensor tensor_from_pointer(py::array& array, const ov::Shape& shape, const ov::element::Type& type) {
    if (type_helpers::get_ov_type(array) == ov::element::string) {
        OPENVINO_THROW("SHARED MEMORY MODE FOR THIS TENSOR IS NOT APPLICABLE! String types can be only copied.");
    }
    if (array_helpers::is_non_native_endian(array)) {
        OPENVINO_THROW(
            "SHARED MEMORY MODE FOR THIS TENSOR IS NOT APPLICABLE! Passed numpy array must have native byte order.");
    }
    auto element_type = (type == ov::element::dynamic) ? Common::type_helpers::get_ov_type(array) : type;

    if (array_helpers::is_contiguous(array)) {
        return ov::Tensor(element_type, shape, const_cast<void*>(array.data()), {});
    }
    OPENVINO_THROW("SHARED MEMORY MODE FOR THIS TENSOR IS NOT APPLICABLE! Passed numpy array must be C contiguous.");
}

ov::Tensor tensor_from_pointer(py::array& array, const ov::Output<const ov::Node>& port) {
    if (type_helpers::get_ov_type(array) == ov::element::string) {
        OPENVINO_THROW("SHARED MEMORY MODE FOR THIS TENSOR IS NOT APPLICABLE! String types can be only copied.");
    }
    if (array_helpers::is_non_native_endian(array)) {
        OPENVINO_THROW(
            "SHARED MEMORY MODE FOR THIS TENSOR IS NOT APPLICABLE! Passed numpy array must have native byte order.");
    }

    auto array_type = type_helpers::get_ov_type(array);
    auto array_shape_size = ov::shape_size(array_helpers::get_shape(array));
    auto port_element_type = port.get_element_type();
    auto port_shape_size = ov::shape_size(port.get_partial_shape().is_dynamic() ? ov::Shape{0} : port.get_shape());

    if (array_helpers::is_contiguous(array)) {
        if (array_type != port_element_type) {
            PyErr_WarnEx(PyExc_RuntimeWarning,
                         "Type of the array and the port are different. Data is going to be casted.",
                         1);
        }
        if (port.get_partial_shape().is_dynamic()) {
            return ov::Tensor(port, const_cast<void*>(array.data(0)));
        }
        if (port_shape_size > array_shape_size) {
            OPENVINO_THROW("Shape of the port exceeds shape of the array.");
        }
        if (port_shape_size < array_shape_size) {
            PyErr_WarnEx(PyExc_RuntimeWarning,
                         "Shape of the port is smaller than shape of the array. Passed data will be cropped.",
                         1);
        }
        return ov::Tensor(port, const_cast<void*>(array.data(0)));
    }

    OPENVINO_THROW("SHARED MEMORY MODE FOR THIS TENSOR IS NOT APPLICABLE! Passed numpy array must be C contiguous.");
}

ov::PartialShape partial_shape_from_list(const py::list& shape) {
    using value_type = ov::Dimension::value_type;
    ov::PartialShape pshape;
    for (py::handle dim : shape) {
        if (py::isinstance<py::int_>(dim)) {
            pshape.insert(pshape.end(), ov::Dimension(dim.cast<value_type>()));
        } else if (py::isinstance<py::str>(dim)) {
            pshape.insert(pshape.end(), ov::Dimension(dim.cast<std::string>()));
        } else if (py::isinstance<ov::Dimension>(dim)) {
            pshape.insert(pshape.end(), dim.cast<ov::Dimension>());
        } else if (py::isinstance<py::list>(dim) || py::isinstance<py::tuple>(dim)) {
            py::list bounded_dim = dim.cast<py::list>();
            if (bounded_dim.size() != 2) {
                throw py::type_error("Two elements are expected in tuple(lower, upper) for dynamic dimension, but " +
                                     std::to_string(bounded_dim.size()) + " elements were given.");
            }
            if (!(py::isinstance<py::int_>(bounded_dim[0]) && py::isinstance<py::int_>(bounded_dim[1]))) {
                throw py::type_error("Incorrect pair of types (" + std::string(py::str(py::type::of(bounded_dim[0]))) +
                                     ", " + std::string(py::str(py::type::of(bounded_dim[1]))) +
                                     ") for dynamic dimension, ints are expected.");
            }
            pshape.insert(pshape.end(),
                          ov::Dimension(bounded_dim[0].cast<value_type>(), bounded_dim[1].cast<value_type>()));
        } else {
            throw py::type_error("Incorrect type " + std::string(py::str(py::type::of(dim))) +
                                 " for dimension. Expected types are: "
                                 "int, str, openvino.Dimension, list/tuple with lower and upper values for "
                                 "dynamic dimension.");
        }
    }
    return pshape;
}

const ov::Tensor& cast_to_tensor(const py::handle& tensor) {
    if (py::isinstance<ov::Tensor>(tensor)) {
        return tensor.cast<const ov::Tensor&>();
    } else if (py::isinstance<RemoteTensorWrapper>(tensor)) {
        return tensor.cast<const RemoteTensorWrapper&>().tensor;
    }

    throw py::type_error("Unable to cast " + std::string(py::str(py::type::of(tensor))) + " object to ov::Tensor");
}

void set_request_tensors(ov::InferRequest& request, const py::dict& inputs) {
    if (!inputs.empty()) {
        for (auto&& input : inputs) {
            // Cast second argument to tensor
            auto tensor = Common::cast_to_tensor(input.second);
            // Check if key is compatible, should be port/string/integer
            if (py::isinstance<ov::Output<const ov::Node>>(input.first)) {
                request.set_tensor(input.first.cast<ov::Output<const ov::Node>>(), tensor);
            } else if (py::isinstance<py::str>(input.first)) {
                request.set_tensor(input.first.cast<std::string>(), tensor);
            } else if (py::isinstance<py::int_>(input.first)) {
                request.set_input_tensor(input.first.cast<size_t>(), tensor);
            } else {
                throw py::type_error("Incompatible key type for tensor named: " + input.first.cast<std::string>());
            }
        }
    }
}

uint32_t get_optimal_number_of_requests(const ov::CompiledModel& actual) {
    try {
        auto supported_properties = actual.get_property(ov::supported_properties);
        OPENVINO_ASSERT(
            std::find(supported_properties.begin(), supported_properties.end(), ov::optimal_number_of_infer_requests) !=
                supported_properties.end(),
            "Can't load network: ",
            ov::optimal_number_of_infer_requests.name(),
            " is not supported!",
            " Please specify number of infer requests directly!");
        return actual.get_property(ov::optimal_number_of_infer_requests);
    } catch (const std::exception& ex) {
        OPENVINO_THROW("Can't load network: ", ex.what(), " Please specify number of infer requests directly!");
    }
}

py::dict outputs_to_dict(InferRequestWrapper& request, bool share_outputs, bool decode_strings) {
    py::dict res;
    for (const auto& out : request.m_outputs) {
        auto t = request.m_request.get_tensor(out);
        if (t.get_element_type() == ov::element::string) {
            if (share_outputs) {
                PyErr_WarnEx(PyExc_RuntimeWarning, "Result of a string type will be copied to OVDict!", 1);
            }
            if (decode_strings) {
                res[py::cast(out)] = string_helpers::string_array_from_tensor(std::move(t));
            } else {
                res[py::cast(out)] = string_helpers::bytes_array_from_tensor(std::move(t));
            }
        } else {
            res[py::cast(out)] = array_helpers::array_from_tensor(std::move(t), share_outputs);
        }
    }
    return res;
}

ov::pass::Serialize::Version convert_to_version(const std::string& version) {
    using Version = ov::pass::Serialize::Version;

    if (version == "UNSPECIFIED") {
        return Version::UNSPECIFIED;
    }
    if (version == "IR_V10") {
        return Version::IR_V10;
    }
    if (version == "IR_V11") {
        return Version::IR_V11;
    }
    OPENVINO_THROW("Invoked with wrong version argument: '",
                   version,
                   "'! The supported versions are: 'UNSPECIFIED'(default), 'IR_V10', 'IR_V11'.");
}

std::shared_ptr<ov::Node> node_from_input_value(NodeInput& input) {
    if (std::shared_ptr<ov::Node>* node = std::get_if<std::shared_ptr<ov::Node>>(&input)) {
        return *node;
    } else if (const int64_t* i_val = std::get_if<int64_t>(&input)) {
        return std::make_shared<ov::op::v0::Constant>(ov::element::Type_t::i64, ov::Shape{}, i_val);
    } else if (const double* f_val = std::get_if<double>(&input)) {
        return std::make_shared<ov::op::v0::Constant>(ov::element::Type_t::f64, ov::Shape{}, f_val);
    } else {
        auto& np_array = std::get<py::array>(input);
        return std::make_shared<ov::op::v0::Constant>(type_helpers::get_ov_type(np_array),
                                                      array_helpers::get_shape(np_array),
                                                      constant_helpers::get_shared_memory(np_array));
    }
}

};  // namespace Common
