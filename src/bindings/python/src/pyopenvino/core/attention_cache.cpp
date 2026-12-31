// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pyopenvino/core/attention_cache.hpp"

#include <pybind11/stl.h>

#include <optional>

#include "openvino/runtime/attention_cache.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "pyopenvino/core/common.hpp"

namespace py = pybind11;

void regclass_AttentionCache(py::module m) {
    py::class_<ov::AttentionCache> cls(m, "AttentionCache");
    cls.doc() = "openvino.AttentionCache is the paged storage for attention state that the plugin of a compiled "
                "model manages, e.g. because it splits the state across devices. When from_compiled_model() returns "
                "None, the application allocates and binds the cache inputs itself. The object keeps the plugin "
                "loaded and may outlive the compiled model; blocks allocated after the compiled model is gone are "
                "bound to no infer request. Everything is model-level: layouts, sizes and block indices refer to the "
                "model as if it were not split. A block index addresses the same tokens (KEY_VALUE) or the same "
                "sequence slot (LINEAR_ATTENTION_STATE) in every layer of the group, and an operation applies to all "
                "tensors of the group. An operation's effect is visible to the next inference when it returns; "
                "operations must not overlap an inference.";

    cls.def("__repr__", [](const ov::AttentionCache& self) {
        return Common::get_simple_repr(self);
    });

    py::class_<ov::AttentionCache::TensorInfo> tensor_info(cls, "TensorInfo");
    tensor_info.doc() = "openvino.AttentionCache.TensorInfo is one model input whose storage the plugin manages.";
    tensor_info.def_readonly("name", &ov::AttentionCache::TensorInfo::name)
        .def_readonly("layer", &ov::AttentionCache::TensorInfo::layer)
        .def_readonly("element_type", &ov::AttentionCache::TensorInfo::element_type)
        .def_readonly("shape", &ov::AttentionCache::TensorInfo::shape);

    py::class_<ov::AttentionCache::GroupInfo> group_info(cls, "GroupInfo");
    group_info.doc() = "openvino.AttentionCache.GroupInfo is one kind of attention state with its own block pool. "
                       "Later versions may add kinds: a consumer must handle a kind it does not know.";
    py::enum_<ov::AttentionCache::GroupInfo::Kind>(group_info, "Kind", py::arithmetic())
        .value("KEY_VALUE", ov::AttentionCache::GroupInfo::Kind::KEY_VALUE)
        .value("LINEAR_ATTENTION_STATE", ov::AttentionCache::GroupInfo::Kind::LINEAR_ATTENTION_STATE);
    group_info.def_readonly("kind", &ov::AttentionCache::GroupInfo::kind)
        .def_readonly("tensors", &ov::AttentionCache::GroupInfo::tensors)
        .def_readonly("block_size", &ov::AttentionCache::GroupInfo::block_size)
        .def_readonly("block_size_in_bytes", &ov::AttentionCache::GroupInfo::block_size_in_bytes);

    cls.def_static(
        "from_compiled_model",
        [](const ov::CompiledModel& compiled_model) -> std::optional<ov::AttentionCache> {
            auto cache = ov::AttentionCache::from_compiled_model(compiled_model);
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
            :raises TypeError: If compiled_model is not an openvino.CompiledModel.
        )");

    cls.def("get_groups",
            &ov::AttentionCache::get_groups,
            py::call_guard<py::gil_scoped_release>(),
            R"(
            :return: The groups the plugin manages.
            :rtype: list[openvino.AttentionCache.GroupInfo]
        )");

    cls.def("get_available_memory",
            &ov::AttentionCache::get_available_memory,
            py::call_guard<py::gil_scoped_release>(),
            R"(
            :return: Memory, in bytes, available to all groups together.
            :rtype: int
            :raises RuntimeError: If the plugin cannot query the device memory.
        )");

    cls.def("allocate",
            &ov::AttentionCache::allocate,
            py::arg("group"),
            py::arg("num_blocks"),
            py::arg("zero_initialize"),
            py::call_guard<py::gil_scoped_release>(),
            R"(
            Allocates blocks for a group that holds none.

            :param group: Index of the group in get_groups().
            :type group: int
            :param num_blocks: Number of blocks, more than 0.
            :type num_blocks: int
            :param zero_initialize: Whether to zero the blocks.
            :type zero_initialize: bool
            :raises RuntimeError: If the group is unknown or already holds blocks, or the devices cannot allocate them.
        )");

    cls.def("reallocate",
            &ov::AttentionCache::reallocate,
            py::arg("group"),
            py::arg("num_blocks"),
            py::arg("zero_initialize_new_blocks"),
            py::call_guard<py::gil_scoped_release>(),
            R"(
            Grows or shrinks a group's storage; the blocks both sizes have keep their contents.

            :param group: Index of the group in get_groups().
            :type group: int
            :param num_blocks: New number of blocks, more than 0.
            :type num_blocks: int
            :param zero_initialize_new_blocks: Whether to zero the blocks the storage gains.
            :type zero_initialize_new_blocks: bool
            :raises RuntimeError: If the group is unknown or holds no blocks, or the devices cannot allocate the new
                storage; the previous storage and its contents stay then.
        )");

    cls.def("deallocate",
            &ov::AttentionCache::deallocate,
            py::arg("group"),
            py::call_guard<py::gil_scoped_release>(),
            R"(
            Frees a group's storage.

            :param group: Index of the group in get_groups().
            :type group: int
            :raises RuntimeError: If the group is unknown.
        )");

    cls.def("get_num_allocated_blocks",
            &ov::AttentionCache::get_num_allocated_blocks,
            py::arg("group"),
            py::call_guard<py::gil_scoped_release>(),
            R"(
            :param group: Index of the group in get_groups().
            :type group: int
            :return: The blocks the group holds now.
            :rtype: int
            :raises RuntimeError: If the group is unknown.
        )");

    cls.def("copy_blocks",
            &ov::AttentionCache::copy_blocks,
            py::arg("group"),
            py::arg("block_copies"),
            py::call_guard<py::gil_scoped_release>(),
            R"(
            Copies blocks within a group, one (source, destination) pair per copy.

            :param group: Index of the group in get_groups().
            :type group: int
            :param block_copies: Source and destination block indices of each copy.
            :type block_copies: list[tuple[int, int]]
            :raises RuntimeError: If the group is unknown or holds no blocks, or a block index is out of range.
        )");

    cls.def("zero_blocks",
            &ov::AttentionCache::zero_blocks,
            py::arg("group"),
            py::arg("block_indices"),
            py::call_guard<py::gil_scoped_release>(),
            R"(
            Zeroes the listed blocks of a group; order and repeats do not matter.

            :param group: Index of the group in get_groups().
            :type group: int
            :param block_indices: Indices of the blocks to zero.
            :type block_indices: list[int]
            :raises RuntimeError: If the group is unknown or holds no blocks, or a block index is out of range.
        )");
}
