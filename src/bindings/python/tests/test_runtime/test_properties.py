# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
import numpy as np
import os
from pathlib import Path

import openvino as ov
import openvino.properties as props
import openvino.properties.hint as hints
import openvino.properties.intel_cpu as intel_cpu
import openvino.properties.intel_auto as intel_auto
import openvino.properties.intel_gpu as intel_gpu
import openvino.properties.intel_gpu.hint as intel_gpu_hint
import openvino.properties.intel_npu as intel_npu
import openvino.properties.device as device
import openvino.properties.log as log
import openvino.properties.mp as mp
import openvino.properties.streams as streams
from openvino import Core, Type, OVAny
from openvino import properties

from tests.utils.helpers import get_relu_model


###
# Base properties API
###
def test_properties_ro_base():
    with pytest.raises(TypeError) as e:
        props.supported_properties("something")
    assert "incompatible function arguments" in str(e.value)


def test_properties_rw_base():
    assert ov.properties.cache_dir == "CACHE_DIR"
    assert props.cache_dir("./test_dir") == ("CACHE_DIR", OVAny("./test_dir"))
    assert properties.cache_dir("./test_dir") == ("CACHE_DIR", OVAny("./test_dir"))

    with pytest.raises(TypeError) as e:
        props.cache_dir(6)
    assert "incompatible function arguments" in str(e.value)


###
# Enum-like values
###
@pytest.mark.parametrize(
    ("ov_enum", "expected_values"),
    [
        (
            props.CacheMode,
            (
                (props.CacheMode.OPTIMIZE_SIZE, "CacheMode.OPTIMIZE_SIZE", 0),
                (props.CacheMode.OPTIMIZE_SPEED, "CacheMode.OPTIMIZE_SPEED", 1),
            ),
        ),
        (
            props.CompatibilityCheck,
            (
                (props.CompatibilityCheck.NOT_APPLICABLE, "CompatibilityCheck.NOT_APPLICABLE", 0),
                (props.CompatibilityCheck.SUPPORTED, "CompatibilityCheck.SUPPORTED", 1),
                (props.CompatibilityCheck.UNSUPPORTED, "CompatibilityCheck.UNSUPPORTED", 2),
            ),
        ),
        (
            props.WorkloadType,
            (
                (props.WorkloadType.DEFAULT, "WorkloadType.DEFAULT", 0),
                (props.WorkloadType.EFFICIENT, "WorkloadType.EFFICIENT", 1),
            ),
        ),
        (
            hints.Priority,
            (
                (hints.Priority.LOW, "Priority.LOW", 0),
                (hints.Priority.MEDIUM, "Priority.MEDIUM", 1),
                (hints.Priority.HIGH, "Priority.HIGH", 2),
                (hints.Priority.DEFAULT, "Priority.MEDIUM", 1),
            ),
        ),
        (
            hints.PerformanceMode,
            (
                (hints.PerformanceMode.LATENCY, "PerformanceMode.LATENCY", 1),
                (hints.PerformanceMode.THROUGHPUT, "PerformanceMode.THROUGHPUT", 2),
                (hints.PerformanceMode.CUMULATIVE_THROUGHPUT, "PerformanceMode.CUMULATIVE_THROUGHPUT", 3),
            ),
        ),
        (
            hints.SchedulingCoreType,
            (
                (hints.SchedulingCoreType.ANY_CORE, "SchedulingCoreType.ANY_CORE", 0),
                (hints.SchedulingCoreType.PCORE_ONLY, "SchedulingCoreType.PCORE_ONLY", 1),
                (hints.SchedulingCoreType.ECORE_ONLY, "SchedulingCoreType.ECORE_ONLY", 2),
            ),
        ),
        (
            hints.ModelDistributionPolicy,
            ((hints.ModelDistributionPolicy.TENSOR_PARALLEL, "ModelDistributionPolicy.TENSOR_PARALLEL", 0),),
        ),
        (
            hints.ExecutionMode,
            (
                (hints.ExecutionMode.PERFORMANCE, "ExecutionMode.PERFORMANCE", 1),
                (hints.ExecutionMode.ACCURACY, "ExecutionMode.ACCURACY", 2),
            ),
        ),
        (
            device.Type,
            (
                (device.Type.INTEGRATED, "Type.INTEGRATED", 0),
                (device.Type.DISCRETE, "Type.DISCRETE", 1),
            ),
        ),
        (
            log.Level,
            (
                (log.Level.NO, "Level.NO", -1),
                (log.Level.ERR, "Level.ERR", 0),
                (log.Level.WARNING, "Level.WARNING", 1),
                (log.Level.INFO, "Level.INFO", 2),
                (log.Level.DEBUG, "Level.DEBUG", 3),
                (log.Level.TRACE, "Level.TRACE", 4),
            ),
        ),
        (
            intel_cpu.TbbPartitioner,
            (
                (intel_cpu.TbbPartitioner.STATIC, "TbbPartitioner.STATIC", 1),
                (intel_cpu.TbbPartitioner.AUTO, "TbbPartitioner.AUTO", 2),
            ),
        ),
        (
            intel_auto.SchedulePolicy,
            (
                (intel_auto.SchedulePolicy.ROUND_ROBIN, "SchedulePolicy.ROUND_ROBIN", 0),
                (intel_auto.SchedulePolicy.DEVICE_PRIORITY, "SchedulePolicy.DEVICE_PRIORITY", 1),
                (intel_auto.SchedulePolicy.DEFAULT, "SchedulePolicy.DEVICE_PRIORITY", 1),
            ),
        ),
        (
            props.QoS,
            (
                (props.QoS.DEFAULT, "QoS.DEFAULT", 0),
                (props.QoS.HIGH, "QoS.HIGH", 1),
                (props.QoS.MEDIUM, "QoS.MEDIUM", 2),
                (props.QoS.LOW, "QoS.LOW", 3),
                (props.QoS.UTILITY, "QoS.UTILITY", 4),
                (props.QoS.ECO, "QoS.ECO", 5),
            ),
        ),
        (
            mp.Parallelism,
            (
                (mp.Parallelism.TENSOR, "Parallelism.TENSOR", 0),
                (mp.Parallelism.PIPELINE, "Parallelism.PIPELINE", 1),
                (mp.Parallelism.DATA, "Parallelism.DATA", 2),
            ),
        ),
    ],
)
def test_properties_enums(ov_enum, expected_values):
    assert ov_enum is not None
    enum_entries = iter(ov_enum.__entries.values())

    for property_obj, property_str, property_int in expected_values:
        assert property_obj == next(enum_entries)[0]
        assert str(property_obj) == property_str
        assert int(property_obj) == property_int


@pytest.mark.parametrize(
    ("proxy_enums", "expected_values"),
    [
        (
            (
                intel_gpu_hint.ThrottleLevel.LOW,
                intel_gpu_hint.ThrottleLevel.MEDIUM,
                intel_gpu_hint.ThrottleLevel.HIGH,
                intel_gpu_hint.ThrottleLevel.DEFAULT,
            ),
            (
                ("Priority.LOW", 0),
                ("Priority.MEDIUM", 1),
                ("Priority.HIGH", 2),
                ("Priority.MEDIUM", 1),
            ),
        ),
    ],
)
def test_conflicting_enum(proxy_enums, expected_values):
    assert len(proxy_enums) == len(expected_values)

    for i in range(len(proxy_enums)):
        assert str(proxy_enums[i]) == expected_values[i][0]
        assert int(proxy_enums[i]) == expected_values[i][1]


###
# Read-Only properties
###
@pytest.mark.parametrize(
    ("ov_property_ro", "expected_value"),
    [
        (props.supported_properties, "SUPPORTED_PROPERTIES"),
        (props.available_devices, "AVAILABLE_DEVICES"),
        (props.model_name, "NETWORK_NAME"),
        (props.optimal_number_of_infer_requests, "OPTIMAL_NUMBER_OF_INFER_REQUESTS"),
        (props.range_for_streams, "RANGE_FOR_STREAMS"),
        (props.optimal_batch_size, "OPTIMAL_BATCH_SIZE"),
        (props.max_batch_size, "MAX_BATCH_SIZE"),
        (props.range_for_async_infer_requests, "RANGE_FOR_ASYNC_INFER_REQUESTS"),
        (props.execution_devices, "EXECUTION_DEVICES"),
        (props.loaded_from_cache, "LOADED_FROM_CACHE"),
        (props.runtime_requirements, "RUNTIME_REQUIREMENTS"),
        (props.compatibility_check, "COMPATIBILITY_CHECK"),
        (device.full_name, "FULL_DEVICE_NAME"),
        (device.architecture, "DEVICE_ARCHITECTURE"),
        (device.type, "DEVICE_TYPE"),
        (device.gops, "DEVICE_GOPS"),
        (device.thermal, "DEVICE_THERMAL"),
        (device.uuid, "DEVICE_UUID"),
        (device.luid, "DEVICE_LUID"),
        (device.capabilities, "OPTIMIZATION_CAPABILITIES"),
        (intel_gpu.device_total_mem_size, "GPU_DEVICE_TOTAL_MEM_SIZE"),
        (intel_gpu.device_max_alloc_mem_size, "GPU_DEVICE_MAX_ALLOC_MEM_SIZE"),
        (intel_gpu.uarch_version, "GPU_UARCH_VERSION"),
        (intel_gpu.execution_units_count, "GPU_EXECUTION_UNITS_COUNT"),
        (intel_gpu.memory_statistics, "GPU_MEMORY_STATISTICS"),
        (intel_npu.device_alloc_mem_size, "NPU_DEVICE_ALLOC_MEM_SIZE"),
        (intel_npu.device_total_mem_size, "NPU_DEVICE_TOTAL_MEM_SIZE"),
        (intel_npu.driver_version, "NPU_DRIVER_VERSION"),
        (intel_npu.compiler_version, "NPU_COMPILER_VERSION"),
        (intel_npu.max_tiles, "NPU_MAX_TILES"),
        (props.qos_info, "QOS_INFO"),
    ],
)
def test_properties_ro(ov_property_ro, expected_value):
    # Test if property is correctly registered
    assert ov_property_ro() == expected_value
    assert ov_property_ro == expected_value


###
# Read-Write properties
###
@pytest.mark.parametrize(
    ("ov_property_rw", "expected_value", "test_values"),
    [
        (
            props.enable_profiling,
            "PERF_COUNT",
            (
                (True, True),
                (False, False),
                (1, True),
                (0, False),
            ),
        ),
        (
            props.cache_dir,
            "CACHE_DIR",
            (("./test_cache", "./test_cache"),),
        ),
        (
            props.cache_mode,
            "CACHE_MODE",
            (
                (props.CacheMode.OPTIMIZE_SIZE, props.CacheMode.OPTIMIZE_SIZE),
                (props.CacheMode.OPTIMIZE_SPEED, props.CacheMode.OPTIMIZE_SPEED),
            ),
        ),
        (
            props.auto_batch_timeout,
            "AUTO_BATCH_TIMEOUT",
            (
                (21, 21),
                (np.uint32(37), 37),
                (21, np.uint32(21)),
                (np.uint32(37), np.uint32(37)),
            ),
        ),
        (
            props.inference_num_threads,
            "INFERENCE_NUM_THREADS",
            (
                (-8, -8),
                (8, 8),
            ),
        ),
        (
            props.compilation_num_threads,
            "COMPILATION_NUM_THREADS",
            ((44, 44),),
        ),
        (props.force_tbb_terminate, "FORCE_TBB_TERMINATE", ((True, True), (False, False))),
        (props.enable_mmap, "ENABLE_MMAP", ((True, True), (False, False))),
        (
            props.weights_path,
            "WEIGHTS_PATH",
            (("./model.bin", "./model.bin"),),
        ),
        (
            props.key_cache_group_size,
            "KEY_CACHE_GROUP_SIZE",
            ((64, 64),),
        ),
        (
            props.value_cache_group_size,
            "VALUE_CACHE_GROUP_SIZE",
            ((64, 64),),
        ),
        (props.key_cache_precision, "KEY_CACHE_PRECISION", ((Type.f32, Type.f32),)),
        (props.value_cache_precision, "VALUE_CACHE_PRECISION", ((Type.f32, Type.f32),)),
        (hints.inference_precision, "INFERENCE_PRECISION_HINT", ((Type.f32, Type.f32),)),
        (
            hints.model_priority,
            "MODEL_PRIORITY",
            ((hints.Priority.LOW, hints.Priority.LOW),),
        ),
        (
            hints.performance_mode,
            "PERFORMANCE_HINT",
            ((hints.PerformanceMode.LATENCY, hints.PerformanceMode.LATENCY),),
        ),
        (
            hints.enable_cpu_pinning,
            "ENABLE_CPU_PINNING",
            (
                (True, True),
                (False, False),
                (1, True),
                (0, False),
            ),
        ),
        (
            hints.enable_cpu_reservation,
            "ENABLE_CPU_RESERVATION",
            (
                (True, True),
                (False, False),
                (1, True),
                (0, False),
            ),
        ),
        (
            hints.scheduling_core_type,
            "SCHEDULING_CORE_TYPE",
            ((hints.SchedulingCoreType.PCORE_ONLY, hints.SchedulingCoreType.PCORE_ONLY),),
        ),
        (
            hints.model_distribution_policy,
            "MODEL_DISTRIBUTION_POLICY",
            (({hints.ModelDistributionPolicy.TENSOR_PARALLEL}, {hints.ModelDistributionPolicy.TENSOR_PARALLEL}),),
        ),
        (
            hints.enable_hyper_threading,
            "ENABLE_HYPER_THREADING",
            (
                (True, True),
                (False, False),
                (1, True),
                (0, False),
            ),
        ),
        (
            hints.execution_mode,
            "EXECUTION_MODE_HINT",
            ((hints.ExecutionMode.PERFORMANCE, hints.ExecutionMode.PERFORMANCE),),
        ),
        (
            hints.num_requests,
            "PERFORMANCE_HINT_NUM_REQUESTS",
            ((8, 8),),
        ),
        (
            hints.allow_auto_batching,
            "ALLOW_AUTO_BATCHING",
            ((True, True),),
        ),
        (
            hints.dynamic_quantization_group_size,
            "DYNAMIC_QUANTIZATION_GROUP_SIZE",
            ((64, 64),),
        ),
        (hints.kv_cache_precision, "KV_CACHE_PRECISION", ((Type.f32, Type.f32),)),
        (
            hints.activations_scale_factor,
            "ACTIVATIONS_SCALE_FACTOR",
            ((0.0, 0.0),),
        ),
        (
            intel_cpu.denormals_optimization,
            "CPU_DENORMALS_OPTIMIZATION",
            ((True, True),),
        ),
        (
            intel_cpu.multi_app_thread_sync_execution,
            "CPU_MULTI_APP_THREAD_SYNC_EXECUTION",
            (
                (True, True),
                (False, False),
                (1, True),
                (0, False),
            ),
        ),
        (
            intel_cpu.sparse_weights_decompression_rate,
            "CPU_SPARSE_WEIGHTS_DECOMPRESSION_RATE",
            (
                (0.1, np.float32(0.1)),
                (2.0, 2.0),
            ),
        ),
        (
            intel_cpu.tbb_partitioner,
            "TBB_PARTITIONER",
            (
                (intel_cpu.TbbPartitioner.STATIC, intel_cpu.TbbPartitioner.STATIC),
                (intel_cpu.TbbPartitioner.AUTO, intel_cpu.TbbPartitioner.AUTO),
            ),
        ),
        (
            intel_auto.device_bind_buffer,
            "DEVICE_BIND_BUFFER",
            (
                (True, True),
                (False, False),
                (1, True),
                (0, False),
            ),
        ),
        (
            intel_auto.enable_startup_fallback,
            "ENABLE_STARTUP_FALLBACK",
            (
                (True, True),
                (False, False),
                (1, True),
                (0, False),
            ),
        ),
        (
            intel_auto.enable_runtime_fallback,
            "ENABLE_RUNTIME_FALLBACK",
            (
                (True, True),
                (False, False),
                (1, True),
                (0, False),
            ),
        ),
        (
            intel_auto.compile_for_all,
            "COMPILE_FOR_ALL",
            (
                (True, True),
                (False, False),
                (1, True),
                (0, False),
            ),
        ),
        (device.id, "DEVICE_ID", (("0", "0"),)),
        (
            log.level,
            "LOG_LEVEL",
            ((log.Level.NO, log.Level.NO),),
        ),
        (
            intel_gpu.enable_loop_unrolling,
            "GPU_ENABLE_LOOP_UNROLLING",
            ((True, True),),
        ),
        (
            intel_gpu.disable_winograd_convolution,
            "GPU_DISABLE_WINOGRAD_CONVOLUTION",
            ((True, True),),
        ),
        (
            intel_gpu_hint.queue_throttle,
            "GPU_QUEUE_THROTTLE",
            ((intel_gpu_hint.ThrottleLevel.LOW, hints.Priority.LOW),),
        ),
        (
            intel_gpu_hint.queue_priority,
            "GPU_QUEUE_PRIORITY",
            ((hints.Priority.LOW, hints.Priority.LOW),),
        ),
        (
            intel_gpu_hint.host_task_priority,
            "GPU_HOST_TASK_PRIORITY",
            ((hints.Priority.LOW, hints.Priority.LOW),),
        ),
        (
            intel_gpu_hint.available_device_mem,
            "AVAILABLE_DEVICE_MEM_SIZE",
            ((128, 128),),
        ),
        (
            intel_gpu_hint.enable_lora_operation,
            "GPU_ENABLE_LORA_OPERATION",
            ((False, False),),
        ),
        (
            intel_gpu_hint.enable_large_allocations,
            "GPU_ENABLE_LARGE_ALLOCATIONS",
            ((True, True),),
        ),
        (
            intel_npu.compilation_mode_params,
            "NPU_COMPILATION_MODE_PARAMS",
            (("optimization-level=1", "optimization-level=1"),),
        ),
        (
            intel_npu.turbo,
            "NPU_TURBO",
            ((True, True),),
        ),
        (
            intel_npu.platform,
            "NPU_PLATFORM",
            (("3720", "3720"),
             ("4000", "4000"),
             ("5010", "5010"),),
        ),
        (
            intel_npu.tiles,
            "NPU_TILES",
            ((128, 128),),
        ),
        (
            intel_npu.bypass_umd_caching,
            "NPU_BYPASS_UMD_CACHING",
            ((True, True),),
        ),
        (
            intel_npu.defer_weights_load,
            "NPU_DEFER_WEIGHTS_LOAD",
            ((True, True),),
        ),
        (
            intel_npu.compiler_dynamic_quantization,
            "NPU_COMPILER_DYNAMIC_QUANTIZATION",
            ((True, True),),
        ),
        (
            intel_npu.run_inferences_sequentially,
            "NPU_RUN_INFERENCES_SEQUENTIALLY",
            ((True, True),),
        ),
        (
            intel_npu.qdq_optimization_aggressive,
            "NPU_QDQ_OPTIMIZATION_AGGRESSIVE",
            ((True, True),),
        ),
        (
            intel_npu.disable_idle_memory_prunning,
            "NPU_DISABLE_IDLE_MEMORY_PRUNING",
            ((True, True),),
        ),
        (
            intel_npu.enable_strides_for,
            "NPU_ENABLE_STRIDES_FOR",
            (("inputs,outputs", "inputs,outputs"),),
        ),
        (
            intel_npu.compiler_type,
            "NPU_COMPILER_TYPE",
            ((intel_npu.CompilerType.DRIVER, intel_npu.CompilerType.DRIVER),
             (intel_npu.CompilerType.PLUGIN, intel_npu.CompilerType.PLUGIN),
             (intel_npu.CompilerType.PREFER_PLUGIN, intel_npu.CompilerType.PREFER_PLUGIN),),
        ),
        (props.enable_weightless, "ENABLE_WEIGHTLESS", ((True, True), (False, False))),
        (
            mp.parallelism,
            "MP_PARALLELISM",
            ((mp.Parallelism.TENSOR, mp.Parallelism.TENSOR),
             (mp.Parallelism.PIPELINE, mp.Parallelism.PIPELINE),
             (mp.Parallelism.DATA, mp.Parallelism.DATA),),
        ),
        (mp.communication_backend, "MP_COMMUNICATION_BACKEND", (("AUTO", "AUTO"),)),
        (mp.communication_timeout_ms, "MP_COMMUNICATION_TIMEOUT_MS", ((0, 0), (5000, 5000))),
        (mp.communication_buffer_size, "MP_COMMUNICATION_BUFFER_SIZE", ((0, 0), (4096, 4096))),
    ],
)
def test_properties_rw(ov_property_rw, expected_value, test_values):
    # Test if property is correctly registered
    assert ov_property_rw() == expected_value
    assert ov_property_rw == expected_value

    # Test if property process values correctly
    for values in test_values:
        property_tuple = ov_property_rw(values[0])
        assert property_tuple[0] == expected_value
        assert property_tuple[1].value == values[1]


###
# Special cases
###
def test_properties_qos_info():
    # QoSInfo is output-only: it is returned by ov::qos_info and cannot be constructed from Python
    with pytest.raises(TypeError):
        props.QoSInfo()
    assert isinstance(props.QoSInfo.level, property)
    assert isinstance(props.QoSInfo.is_overridden, property)
    assert props.QoSInfo.level.fset is None
    assert props.QoSInfo.is_overridden.fset is None
    # __eq__ is defined without __hash__, so instances are intentionally unhashable
    assert props.QoSInfo.__hash__ is None


@pytest.mark.parametrize("level", [props.QoS.DEFAULT, props.QoS.HIGH, props.QoS.MEDIUM,
                                   props.QoS.LOW, props.QoS.UTILITY, props.QoS.ECO])
def test_properties_qos(level):
    # Access through the public openvino.properties module, which wraps the binding in Property
    assert props.qos == "QOS"
    assert props.qos() == "QOS"

    property_tuple = props.qos(level)
    assert property_tuple[0] == "QOS"
    assert property_tuple[1].value == level


@pytest.mark.parametrize("level", [props.QoS.DEFAULT, props.QoS.HIGH, props.QoS.MEDIUM,
                                   props.QoS.LOW, props.QoS.UTILITY, props.QoS.ECO])
def test_properties_qos_from_ov_any(level):
    # ov::Any holding ov::QoS must convert back to the Python QoS enum, not a string or int
    value = OVAny(level).value
    assert isinstance(value, props.QoS)
    assert value == level


def test_properties_qos_in_config_dict():
    config = dict([props.qos(props.QoS.ECO)])  # noqa: C406
    assert list(config.keys()) == ["QOS"]
    assert config["QOS"].value == props.QoS.ECO


@pytest.mark.parametrize(
    "config",
    [
        dict([props.trace_model_info({"model_name": "from_python"})]),  # noqa: C406
        {"TRACE_MODEL_INFO": {"model_name": "from_python"}},
    ],
)
def test_properties_trace_model_info(device, config):
    assert props.trace_model_info == "TRACE_MODEL_INFO"
    assert props.trace_model_info() == "TRACE_MODEL_INFO"

    core = Core()
    if props.trace_model_info() not in core.get_property(device, props.supported_properties):
        pytest.skip(f"{device} does not support the {props.trace_model_info()} property")
    compiled_model = core.compile_model(get_relu_model(), device, config)
    assert compiled_model.get_property(props.model_name) == "from_python"


# The qos_info tests below need a device that supports QOS (NPU with the command queue QoS driver extension).
# Python tests do not run on such a device in CI, so these tests are always skipped there and must be run manually,
def skip_if_qos_not_supported(core, device):
    # QOS is registered only by devices (and drivers) that support Quality of Service
    if props.qos() not in core.get_property(device, props.supported_properties):
        pytest.skip(f"{device} does not support the {props.qos()} property")


@pytest.mark.parametrize("level", [props.QoS.HIGH, props.QoS.MEDIUM, props.QoS.LOW,
                                   props.QoS.UTILITY, props.QoS.ECO])
def test_properties_qos_info_requested_level(device, level):
    core = Core()
    skip_if_qos_not_supported(core, device)
    compiled_model = core.compile_model(get_relu_model(), device, dict([props.qos(level)]))  # noqa: C406

    info = compiled_model.get_property(props.qos_info)
    assert isinstance(info, props.QoSInfo)
    # The driver/OS may adjust the effective level, so only require a concrete level, not the requested one
    assert info.level != props.QoS.DEFAULT
    assert info.is_overridden is True
    assert str(info.level).split(".")[-1] in repr(info)


def test_properties_qos_info_driver_default(device):
    core = Core()
    skip_if_qos_not_supported(core, device)
    compiled_model = core.compile_model(get_relu_model(), device)

    info = compiled_model.get_property(props.qos_info)
    # The reported level is the resolved driver/OS default, never DEFAULT
    assert info.level != props.QoS.DEFAULT
    assert info.is_overridden is False


def test_properties_qos_info_equality_and_immutability(device):
    core = Core()
    skip_if_qos_not_supported(core, device)
    compiled_model = core.compile_model(get_relu_model(), device, dict([props.qos(props.QoS.LOW)]))  # noqa: C406

    info = compiled_model.get_property(props.qos_info)
    assert info.is_overridden is True
    assert info == compiled_model.get_property(props.qos_info)
    assert info != "LOW"

    # Resetting to DEFAULT clears the override, so is_overridden is guaranteed to change
    compiled_model.set_property(dict([props.qos(props.QoS.DEFAULT)]))  # noqa: C406
    updated_info = compiled_model.get_property(props.qos_info)
    assert updated_info.level != props.QoS.DEFAULT
    assert updated_info.is_overridden is False
    assert updated_info != info

    with pytest.raises(AttributeError):
        info.level = props.QoS.ECO
    with pytest.raises(AttributeError):
        info.is_overridden = False
    with pytest.raises(TypeError):
        hash(info)


def test_compiled_blob_property():
    assert hints.compiled_blob == "COMPILED_BLOB"
    compiled_blob = hints.compiled_blob(ov.Tensor(Type.u8, [2, 5]))

    assert compiled_blob[0] == "COMPILED_BLOB"
    assert compiled_blob[1].value.element_type == Type.u8
    assert compiled_blob[1].value.shape == [2, 5]


def test_properties_device_priorities():
    assert device.priorities == "MULTI_DEVICE_PRIORITIES"
    assert device.priorities("CPU,GPU") == ("MULTI_DEVICE_PRIORITIES", OVAny("CPU,GPU,"))
    assert device.priorities("CPU", "GPU") == ("MULTI_DEVICE_PRIORITIES", OVAny("CPU,GPU,"))

    with pytest.raises(TypeError) as e:
        value = 6
        device.priorities("CPU", value)
    assert f"Incorrect passed value: {value} , expected string values." in str(e.value)


def test_properties_device_properties():
    assert device.properties() == "DEVICE_PROPERTIES"

    def make_dict(*arg):
        return dict(  # noqa: C406
            [*arg])

    def check(value1, value2):
        assert device.properties(value1) == ("DEVICE_PROPERTIES", OVAny(value2))

    check({"CPU": {streams.num: 2}},
          {"CPU": {"NUM_STREAMS": 2}})
    check({"CPU": make_dict(streams.num(2))},
          {"CPU": {"NUM_STREAMS": streams.Num(2)}})
    check({"GPU": make_dict(hints.inference_precision(Type.f32))},
          {"GPU": {"INFERENCE_PRECISION_HINT": Type.f32}})
    check({"CPU": make_dict(streams.num(2), hints.inference_precision(Type.f32))},
          {"CPU": {"INFERENCE_PRECISION_HINT": Type.f32, "NUM_STREAMS": streams.Num(2)}})
    check({"CPU": make_dict(streams.num(2), hints.inference_precision(Type.f32)),
           "GPU": make_dict(streams.num(1), hints.inference_precision(Type.f16))},
          {"CPU": {"INFERENCE_PRECISION_HINT": Type.f32, "NUM_STREAMS": streams.Num(2)},
           "GPU": {"INFERENCE_PRECISION_HINT": Type.f16, "NUM_STREAMS": streams.Num(1)}})


def test_properties_devices_utilization_threshold():
    # Assert the property name is correctly registered
    assert intel_auto.devices_utilization_threshold == "DEVICES_UTILIZATION_THRESHOLD"

    def check(value1, value2):
        ret = intel_auto.devices_utilization_threshold(value1)
        assert ret[0] == "DEVICES_UTILIZATION_THRESHOLD"
        assert ret[1].value == value2

    # Test cases for different input formats and expected outputs
    check({"GPU": 88}, {"GPU": 88})
    check({"CPU": 75, "GPU": 88}, {"CPU": 75, "GPU": 88})
    with pytest.raises(TypeError) as e:
        value = {"GPU": "75"}
        intel_auto.devices_utilization_threshold(value)
    assert "incompatible function arguments" in str(e.value)

    with pytest.raises(TypeError) as e:
        value = {23: "CPU"}
        intel_auto.devices_utilization_threshold(value)
    assert "incompatible function arguments" in str(e.value)


def test_properties_perf_curve_table():
    # Assert the property name is correctly registered
    assert intel_auto.perf_curve_table == "PERF_CURVE_TABLE"

    def check(value1, value2):
        ret = intel_auto.perf_curve_table(value1)
        assert ret[0] == "PERF_CURVE_TABLE"
        assert ret[1].value == value2

    # Nested dict form: device -> {utilization: score}
    check({"CPU": {0: 0.0, 100: 100.0}}, {"CPU": {0: 0.0, 100: 100.0}})
    check({"CPU": {50: 25.5}, "NPU": {50: 40.0}},
          {"CPU": {50: 25.5}, "NPU": {50: 40.0}})

    # String form is accepted and parsed to the same nested map.
    check("{CPU:{0:0,100:100}}", {"CPU": {0: 0.0, 100: 100.0}})

    # bool is accepted as int/float (bool is an int subclass in Python).
    check({"CPU": {True: 1.0}}, {"CPU": {1: 1.0}})
    check({"CPU": {10: True}}, {"CPU": {10: 1.0}})

    # Type mismatches are rejected by pybind11's overload dispatch with TypeError.
    with pytest.raises(TypeError) as e:
        intel_auto.perf_curve_table({23: {0: 1.0}})
    assert "incompatible function arguments" in str(e.value)

    with pytest.raises(TypeError) as e:
        intel_auto.perf_curve_table({"CPU": {0: "high"}})
    assert "incompatible function arguments" in str(e.value)


def test_properties_perf_curve_table_set_property_roundtrip():
    core = Core()
    # AUTO is a bundled virtual plugin; skip if it cannot be loaded in this environment.
    try:
        core.get_property("AUTO", props.supported_properties)
    except RuntimeError:
        pytest.skip("AUTO plugin is not available in this environment")

    # Dict form: the helper builds a typed PerfCurveTable, so set/get round-trips to a dict.
    expected = {"CPU": {0: 0.0, 100: 100.0}, "NPU": {50: 40.0}}
    core.set_property("AUTO", intel_auto.perf_curve_table(expected))
    assert core.get_property("AUTO", intel_auto.perf_curve_table) == expected

    # Helper string form is parsed to the same typed map before it is set.
    core.set_property("AUTO", intel_auto.perf_curve_table("{CPU:{0:0,100:100}}"))
    assert core.get_property("AUTO", intel_auto.perf_curve_table) == {"CPU": {0: 0.0, 100: 100.0}}

    # Raw string in a property dict exercises py_object_to_any -> validator parsing.
    core.set_property("AUTO", {"PERF_CURVE_TABLE": "{NPU:{0:0,100:50}}"})
    assert core.get_property("AUTO", intel_auto.perf_curve_table) == {"NPU": {0: 0.0, 100: 50.0}}

    # Semantic rules are enforced by PerfCurveTableValidator at set_property time.
    with pytest.raises(RuntimeError):
        core.set_property("AUTO", intel_auto.perf_curve_table({"CPU": {}}))        # empty curve
    with pytest.raises(RuntimeError):
        core.set_property("AUTO", intel_auto.perf_curve_table({"XXX": {0: 1.0}}))  # non-whitelisted device
    with pytest.raises(RuntimeError):
        core.set_property("AUTO", {"PERF_CURVE_TABLE": "not-a-valid-table"})       # unparsable string


def test_properties_low_power_device():
    assert intel_auto.low_power_device == "LOW_POWER_DEVICE"

    property_tuple = intel_auto.low_power_device("NPU")
    assert property_tuple[0] == "LOW_POWER_DEVICE"
    assert property_tuple[1].value == "NPU"


def test_properties_streams():
    # Test extra Num class
    assert streams.Num().to_integer() == -1
    assert streams.Num(2).to_integer() == 2
    assert streams.Num.AUTO.to_integer() == -1
    assert streams.Num.NUMA.to_integer() == -2
    # Test RW property
    property_tuple = streams.num(streams.Num.AUTO)
    assert property_tuple[0] == "NUM_STREAMS"
    assert property_tuple[1].value == -1

    property_tuple = streams.num(42)
    assert property_tuple[0] == "NUM_STREAMS"
    assert property_tuple[1].value == 42


def test_properties_capability():
    assert device.Capability.FP32 == "FP32"
    assert device.Capability.BF16 == "BF16"
    assert device.Capability.FP16 == "FP16"
    assert device.Capability.INT8 == "INT8"
    assert device.Capability.INT16 == "INT16"
    assert device.Capability.BIN == "BIN"
    assert device.Capability.WINOGRAD == "WINOGRAD"
    assert device.Capability.EXPORT_IMPORT == "EXPORT_IMPORT"


def test_properties_memory_type_gpu():
    assert intel_gpu.MemoryType.surface == "GPU_SURFACE"
    assert intel_gpu.MemoryType.buffer == "GPU_BUFFER"


def test_properties_capability_gpu():
    assert intel_gpu.CapabilityGPU.HW_MATMUL == "GPU_HW_MATMUL"
    assert intel_gpu.CapabilityGPU.USM_MEMORY == "GPU_USM_MEMORY"


def test_properties_hint_model():
    # Temporary imports
    from tests.utils.helpers import generate_add_model

    model = generate_add_model()

    assert properties.hint.model() == "MODEL_PTR"
    assert hints.model == "MODEL_PTR"

    property_tuple = hints.model(model)
    assert property_tuple[0] == "MODEL_PTR"


def test_single_property_setting(device):
    core = Core()

    core.set_property(device, streams.num(streams.Num.AUTO))

    assert props.streams.Num.AUTO.to_integer() == -1
    assert isinstance(core.get_property(device, streams.num()), int)


def test_property_pathlib_path(device):
    core = Core()

    core.set_property(device, {"CACHE_DIR": Path("./test_cache")})
    assert core.get_property(device, props.cache_dir) == str(Path("./test_cache"))


@pytest.mark.skipif(
    os.environ.get("TEST_DEVICE", "CPU") != "CPU",
    reason=f"Cannot run test on device {os.environ.get('TEST_DEVICE')}, Plugin specific test"
)
@pytest.mark.parametrize(
    "properties_to_set",
    [
        # Dict from list of tuples
        dict(  # noqa: C406
            [  # noqa: C406
                props.enable_profiling(True),
                props.cache_dir("./"),
                props.inference_num_threads(9),
                hints.inference_precision(Type.f32),
                hints.performance_mode(hints.PerformanceMode.LATENCY),
                hints.enable_cpu_pinning(True),
                hints.scheduling_core_type(hints.SchedulingCoreType.PCORE_ONLY),
                hints.enable_hyper_threading(True),
                hints.num_requests(12),
                intel_cpu.multi_app_thread_sync_execution(True),
                streams.num(5),
            ],
        ),
        # Pure dict
        {
            props.enable_profiling: True,
            props.cache_dir: "./",
            props.inference_num_threads: 9,
            hints.inference_precision: Type.f32,
            hints.performance_mode: hints.PerformanceMode.LATENCY,
            hints.enable_cpu_pinning: True,
            hints.scheduling_core_type: hints.SchedulingCoreType.PCORE_ONLY,
            hints.enable_hyper_threading: True,
            hints.num_requests: 12,
            intel_cpu.multi_app_thread_sync_execution: True,
            streams.num: 5,
        },
        # Mixed dict
        {
            props.enable_profiling: True,
            "CACHE_DIR": "./",
            props.inference_num_threads: 9,
            "INFERENCE_PRECISION_HINT": Type.f32,
            hints.performance_mode: hints.PerformanceMode.LATENCY,
            hints.scheduling_core_type: hints.SchedulingCoreType.PCORE_ONLY,
            hints.num_requests: 12,
            "CPU_MULTI_APP_THREAD_SYNC_EXECUTION": True,
            "NUM_STREAMS": streams.Num(5),
            "ENABLE_MMAP": False,
        },
    ],
)
def test_core_cpu_properties(properties_to_set):
    core = Core()

    if "Intel" not in core.get_property("CPU", "FULL_DEVICE_NAME"):
        pytest.skip("This test runs only on openvino intel cpu plugin")
    core.set_property(properties_to_set)

    # RW properties
    assert core.get_property("CPU", props.enable_profiling) is True
    assert core.get_property("CPU", props.cache_dir) == "./"
    assert core.get_property("CPU", props.inference_num_threads) == 9
    assert core.get_property("CPU", intel_cpu.multi_app_thread_sync_execution) is True
    assert core.get_property("CPU", streams.num) == 5

    # RO properties
    assert isinstance(core.get_property("CPU", props.supported_properties), dict)
    assert isinstance(core.get_property("CPU", props.available_devices), list)
    assert isinstance(core.get_property("CPU", props.optimal_number_of_infer_requests), int)
    assert isinstance(core.get_property("CPU", props.range_for_streams), tuple)
    assert isinstance(core.get_property("CPU", props.range_for_async_infer_requests), tuple)
    assert isinstance(core.get_property("CPU", device.full_name), str)
    assert isinstance(core.get_property("CPU", device.capabilities), list)


@pytest.mark.skipif(
    os.environ.get("TEST_DEVICE", "CPU") != "CPU",
    reason=f"Cannot run test on device {os.environ.get('TEST_DEVICE')}, Plugin specific test"
)
def test_compiled_model_cpu_multi_app_thread_sync_execution_property():
    from tests.utils.helpers import generate_add_model

    core = Core()

    if "Intel" not in core.get_property("CPU", "FULL_DEVICE_NAME"):
        pytest.skip("This test runs only on openvino intel cpu plugin")

    compiled_model = core.compile_model(
        generate_add_model(),
        "CPU",
        dict([
            intel_cpu.multi_app_thread_sync_execution(True),
            # Pinning must be disabled: it's rejected when combined with this property.
            hints.enable_cpu_pinning(False),
            streams.num(4),
        ]),
    )

    supported_properties = compiled_model.get_property(props.supported_properties)
    assert intel_cpu.multi_app_thread_sync_execution() in supported_properties


@pytest.mark.skipif(
    os.environ.get("TEST_DEVICE", "CPU") != "CPU",
    reason=f"Cannot run test on device {os.environ.get('TEST_DEVICE')}, Plugin specific test"
)
def test_compiled_model_cpu_multi_app_thread_sync_execution_rejects_cpu_pinning():
    from tests.utils.helpers import generate_add_model

    core = Core()

    if "Intel" not in core.get_property("CPU", "FULL_DEVICE_NAME"):
        pytest.skip("This test runs only on openvino intel cpu plugin")

    # Caller-thread sync alters the caller's own affinity under pinning, so the plugin must
    # reject this combination explicitly.
    with pytest.raises(RuntimeError):
        core.compile_model(
            generate_add_model(),
            "CPU",
            dict([
                intel_cpu.multi_app_thread_sync_execution(True),
                hints.enable_cpu_pinning(True),
                streams.num(4),
            ]),
        )
