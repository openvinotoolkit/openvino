// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pyopenvino/core/attention_cache.hpp"

#include <pybind11/stl.h>

#include <optional>

#include "openvino/runtime/attention_cache.hpp"
#include "openvino/runtime/compiled_model.hpp"

namespace py = pybind11;

void regclass_AttentionCache(py::module m) {
    py::class_<ov::CacheTensorInfo> tensor_info(m, "CacheTensorInfo");
    tensor_info.doc() = "openvino.CacheTensorInfo is one model input whose storage the plugin manages.";
    tensor_info.def_readonly("name", &ov::CacheTensorInfo::name)
        .def_readonly("layer", &ov::CacheTensorInfo::layer)
        .def_readonly("element_type", &ov::CacheTensorInfo::element_type)
        .def_readonly("shape", &ov::CacheTensorInfo::shape);

    py::class_<ov::CacheGroupInfo> group_info(m, "CacheGroupInfo");
    group_info.doc() = "openvino.CacheGroupInfo is one kind of attention state with its own block pool. "
                       "Later versions may add kinds: a consumer must handle a kind it does not know.";
    py::enum_<ov::CacheGroupInfo::GroupKind>(group_info, "GroupKind", py::arithmetic())
        .value("KEY_VALUE", ov::CacheGroupInfo::GroupKind::KEY_VALUE)
        .value("LINEAR_ATTENTION_STATE", ov::CacheGroupInfo::GroupKind::LINEAR_ATTENTION_STATE);
    group_info.def_readonly("kind", &ov::CacheGroupInfo::kind)
        .def_readonly("tensors", &ov::CacheGroupInfo::tensors)
        .def_readonly("block_size", &ov::CacheGroupInfo::block_size)
        .def_readonly("block_size_in_bytes", &ov::CacheGroupInfo::block_size_in_bytes);

    py::class_<ov::AttentionCache> cls(m, "AttentionCache");
    cls.doc() = "openvino.AttentionCache is the paged storage for attention state that the plugin of a compiled "
                "model manages. Everything is model-level, as if the model were not split.";

    cls.def_static(
        "from_compiled_model",
        [](const ov::CompiledModel& compiled_model) -> std::optional<ov::AttentionCache> {
            auto cache = ov::AttentionCache::from(compiled_model);
            if (!cache) {
                return std::nullopt;
            }
            return cache;
        },
        py::arg("compiled_model"),
        R"(
            :param compiled_model: The compiled model.
            :type compiled_model: openvino.CompiledModel
            :return: The storage the plugin of the model manages, or None if the application allocates it.
            :rtype: Optional[openvino.AttentionCache]
        )");

    cls.def("get_groups",
            &ov::AttentionCache::get_groups,
            R"(
            :return: The groups the plugin manages.
            :rtype: list[openvino.CacheGroupInfo]
        )");

    cls.def("get_available_memory",
            &ov::AttentionCache::get_available_memory,
            R"(
            :return: Memory, in bytes, available to all groups together.
            :rtype: int
        )");

    cls.def("allocate",
            &ov::AttentionCache::allocate,
            py::arg("group"),
            py::arg("num_blocks"),
            py::arg("zero_initialize"),
            py::call_guard<py::gil_scoped_release>(),
            R"(
            Allocates blocks for a group that holds none.
        )");

    cls.def("reallocate",
            &ov::AttentionCache::reallocate,
            py::arg("group"),
            py::arg("num_blocks"),
            py::arg("zero_initialize_new_blocks"),
            py::call_guard<py::gil_scoped_release>(),
            R"(
            Grows or shrinks a group's storage; the blocks both sizes have keep their contents.
        )");

    cls.def("deallocate",
            &ov::AttentionCache::deallocate,
            py::arg("group"),
            py::call_guard<py::gil_scoped_release>(),
            R"(
            Frees a group's storage.
        )");

    cls.def("get_num_allocated_blocks",
            &ov::AttentionCache::get_num_allocated_blocks,
            py::arg("group"),
            R"(
            :return: The blocks the group holds now.
            :rtype: int
        )");

    cls.def("copy_blocks",
            &ov::AttentionCache::copy_blocks,
            py::arg("group"),
            py::arg("block_copy_map"),
            py::call_guard<py::gil_scoped_release>(),
            R"(
            Copies blocks within a group, each source block to its destination blocks.
        )");

    cls.def("zero_blocks",
            &ov::AttentionCache::zero_blocks,
            py::arg("group"),
            py::arg("block_indices"),
            py::call_guard<py::gil_scoped_release>(),
            R"(
            Zeroes the listed blocks of a group.
        )");
}
