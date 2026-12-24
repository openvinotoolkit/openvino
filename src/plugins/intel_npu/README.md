# NPU Plugin

## Introduction  
<br>

This is the OpenVINO Plugin for Intel&reg; Neural Processing Unit (NPU) devices.
<br>

## Supported Platforms

OpenVINO™ toolkit is officially supported and validated on the following platforms:

| Host                          | NPU device  | PCI Device ID  | OS (64-bit)                              |
| :---                          | :---        | :---           | :---                                     |
| Meteor Lake (integrated NPU)  | NPU 3720    | 0x7D1D         | Ubuntu* 22, Ubuntu* 24, MS Windows* 11   |
| Arrow Lake (integrated NPU)   | NPU 3720    | 0xAD1D         | Ubuntu* 22, Ubuntu* 24, MS Windows* 11   |
| Lunar Lake (integrated NPU)   | NPU 4000    | 0x643E         | Ubuntu* 22, Ubuntu* 24, MS Windows* 11   |
| Panther Lake (integrated NPU) | NPU 5010    | 0xB03E         | Ubuntu* 22, Ubuntu* 24, MS Windows* 11   |
| Wildcat Lake (integrated NPU) | NPU 5020    | 0xFD3E         | Ubuntu* 22, Ubuntu* 24, MS Windows* 11   |
| Nova Lake (integrated NPU)    | NPU 6010    | 0xD71D         | Ubuntu* 22, Ubuntu* 24, MS Windows* 11   |
<br>

## High Level Design

The NPU compiler library was first introduced in the OpenVINO 2026.0 release package as a preview feature (`Compiler-In-Plugin`).  
Starting with the 2026.1 release, `Compiler-In-Plugin` becomes the preferred compiler type used by the NPU Plugin.  
Users can override the default compiler selection by setting `ov::intel_npu::compiler_type`. For more details, see [ov::intel_npu::compiler_type](#ovintel_npucompiler_type).

```mermaid
graph TD
    OpenVINO --> NPU_Plugin

    NPU_Plugin --> CompilerAdapter
    NPU_Plugin --> InferRequest
    NPU_Plugin --> CompiledModel

    CompilerAdapter --> |NPU_COMPILER_TYPE=PLUGIN|CompilerInPlugin
    CompilerAdapter --> |NPU_COMPILER_TYPE=DRIVER|Driver

    CompiledModel --> Driver
    InferRequest --> Driver

    Driver --> CompilerInDriver
    Driver --> NPU_HW

```
<br>

## Description

NPU Plugin is a software library that:
* Implements the unified OpenVINO Plugin API used to compile and execute neural networks on NPU devices.
* Uses either the graph extension API exposed by the driver or the NPU Compiler included in the package to convert an 'ov::Model' into a proprietary neural network format. The compiler performs platform specific optimizations in order to efficiently schedule the execution of layers and memory transactions on various NPU hardware submodules.
* Uses the Level Zero API implemented by the NPU user mode driver (UMD) to execute inferences on the device.

The plugin library is included inside the OpenVINO package while the compiler library can be packaged either inside UMD (and released separately) or inside the OpenVINO package.  
Note: Aligning with the platform and OpenVINO documentation, neural networks will be referred to with the more generic term of models in the rest of this document.
<br>

## Model Compilation

NPU plugin implements the OpenVINO `IPlugin::compile_model(...)` API that converts the model representation into a proprietary format that can be executed on the NPU device:

```
    ov::CompiledModel compiled_model = core.compile_model(model, "NPU" [, config]);
```

### Model caching

There are two important compilation related metrics when executing models on NPU devices:
* First Ever Inference Latency (FEIL): Measures all steps required to compile and execute a model on the device for the first time. It includes model compilation time, the time required to load and initialize the model on the device and the first inference execution.
* First Inference Latency (FIL): Measures the time required to load and initialize the pre-compiled model on the device and the first inference execution.  

Two different model caching mechanisms are available for the plugin to use to improve FIL:


#### UMD dynamic model caching

UMD model caching is enabled by default in the current NPU driver to improve time to first inference (FIL). The model is stored in the cache after the compilation (included in FEIL) based on a hash key. The UMD generates the key from the input IR model and build arguments and then requests the DirectX Shader cache session to store the model with the computed key. Any subsequent request to compile the same IR model with the same arguments would cause the pre-compiled model to be read from the cache instead of being recompiled.
Note: UMD model caching is bypassed when the model is compiled using the compiler library present in the OpenVINO package.

#### OpenVINO model caching

It is enabled when `ov::cache_dir` property is set and it is a common mechanism for all OpenVINO plugins. UMD model caching will be automatically bypassed by the NPU plugin when `ov::cache_dir` is set so the model will only be stored in the OpenVINO cache after the compilation. When a cache hit occurs for subsequent compilation requests, plugin will import the model instead of recompiling it.

More details about OpenVINO model caching can be found here: [Model Caching Overview](https://docs.openvino.ai/2023.0/openvino_docs_OV_UG_Model_caching_overview.html).
<br>

## Model Execution

NPU plugin will use the Level Zero (L0) API to execute the precompiled model on the NPU Device. The inference is executed as a standard L0 workload by describing the required tasks inside a command list and by submitting the list to the command queue for execution. The plugin will not use the CPU to execute any part of the inference workload. No pre/post processing workloads are executed on the CPU either, the entire inference will be offloaded on the NPU device.

### Device management

There is currently no support for multiple devices, which means only one level-zero device will be enumerated during level-zero backend initialization. Support for multiple devices will be added in future releases.

### Inference pipeline

The result of the model compilation is represented through an IGraph object, which contains a valid level zero graph handle that can later be used to execute multiple inferences in parallel for the same model. By default, weights are loaded into the NPU memory right after the model is compiled, but this step can be postponed until the creation of the first inference request through the use of an internal NPU property: "NPU_DEFER_WEIGHTS_LOAD".

Users can create one or more inference requests for a compiled model using OpenVINO API:

```
    ov::InferRequest request = compiled_model.create_infer_request();
```

One unique level zero command queue is currently used to execute all inference requests created for the same model.


### Memory allocation

Each inference request is linked to an already compiled model and maintains a reference to the common model description. The level zero (user mode) driver parses the model description and returns the number and size of input/output buffers that need to be allocated per inference request. NPU plugin allocates input/output buffers through dedicated level zero API. Pointers to input/output buffers need to be provided when the command list is created so a different command list is used for each inference request.  

The set of input and output buffers allocated by the NPU plugin for each inference request can be retrieved using the following API:
```
    ov::Tensor requestTensor = inferRequest.get_tensor(tensor_name);
```

Users can access the "data" member of the specified tensor and can directly populate it or read it. This is the recommended usage of input and output buffers that guarantees no extra copies will be performed by the NPU plugin.  

Alternatively, users can configure different input or output buffers to be used during inference:
```
    inferRequest.set_tensor(tensor_name, tensor);
```

Since these tensors are not natively accessible by the NPU device, plugin will perform the required memory copies to and from the original buffers that were allocated when the inference request was created. This has an impact on the inference latency and should be avoided whenever possible.

Once the inference request is created and input/output tensors are prepared for the inference, the execution can be triggered either synchronously or asynchronously:
* Synchronous execution:
```
    inferRequest.infer();
```
* Asynchronous execution using:
```
    inferRequest.start_async();
    inferRequest.wait(); // optional, in case user callback is not provided
```

Multiple inferences can be executed in parallel, either from the same application thread through the use of asynchronous methods or from multiple threads with any of the available methods (synchronous or asynchronous). There is an optimal number of inference requests to be executed in parallel that would yield the best throughput without impacting the latency observed for each inference. This optimal number of requests is different for each model and depends on the ratio between the duration of the model execution on the DPU HW (Tiles) and the rest of the latency required to pass the request through the entire software stack. The NPU plugin returns the optimal number of inference requests through a dedicated property (`ov::optimal_number_of_infer_requests`).

Note: the current implementation of this property does not estimate or check the duration of the model execution. A fixed number of recommended inference requests is currently returned based on the existing performance data gathered from a reduced set of models with different topologies.
<br>

Developers and contributors can find more details on the internal design of an inference request [here](./docs/inference-request.md).

## Supported Properties

Properties can be used to query and adjust the behavior of the NPU plugin itself or various parameters that control model compilation and execution.  
Starting from Openvino 2025.2 the list of supported properties is constructed dynamically in NPU plugin, based on current system configuration. Properties can be included or excluded from supported properties list based on whether there is full compiler and/or driver support for them. If the compiler from the currently installed driver does not support a property, that property will be disabled and not advertised in supported properties list.

Properties will get registered and advertised based on the following logic:
- Does the compiler report supported properties? (older compilers from driver do not)
    - Yes:
        - check if property is supported by compiler
            - if supported: advertise in supported_properties
            - if NOT supported: don't advertise in supported properties
    - No (fallback to legacy mode):
        - check if property's support version >= compiler version
            - true: advertise in supported properties
            - false: don't advertise in supported properties


Note: this logic does not affect OptionMode::Runtime type of options/properties. Those will get registered w/o any criteria, with the exception of some special cases, like NPU_TURBO or WORKLOAD_TYPE (which are tied to driver graph extension version).

### Property manager and configuration flow

The property manager handles individual property requests through `getProperty`, `setProperty`, and
`isPropertySupported`. For compilation, import, and query operations, it also provides
`getMergedConfigAndUnknownProperties`, which returns a merged `Config` and an `ov::AnyMap` of properties that are not
consumed by the plugin.

The merged `Config` is shared with the compiler, import path, and other runtime components. During compilation and
import, the `Config` and `unknownProperties` are passed together to the compiled model, which uses them to initialize its
property manager. Compiler-supported internal options are kept in `Config`; only the remaining unconsumed properties are
forwarded in `unknownProperties`.

The detailed property and configuration design, is described in [NPU Properties](./docs/npu-properties-howto.md).

The following methods are made available to return the value of a given property (at core level or model specific):
```
    plugin_properties = ov.get_property("NPU", <property_name>);
    [...]
    model_properties = compiled_model.get_property(<property_name>);
```

The following methods are made available to set the value of a given property (at core level or model specific):
```
    ov.set_property("NPU", {{Key, Value}});
    [...]
    compiled_model.set_property({{Key, Value}});
```

To obtain the list of supported properties:
```
    plugin_supported_properties = core.get_property("NPU", ov::supported_properties);
    [...]
    model_supported_properties = compiled_model.get_property(ov::supported_properties);
```

The following properties are supported (may differ based on current system configuration: driver version, compiler version):

| Parameter Name |            | Description | Supported Values | Default Value |
| :---           | :---       | :---        |:---              |:--            |
| `ov::supported_properties`/</br>`SUPPORTED_METRICS`/</br>`SUPPORTED_CONFIG_KEYS` | RO | Returns a list of all supported properties.</br> Can be queried on runtime. | `N/A` | `N/A` |
| `ov::caching_properties`/</br>`CACHING_PROPERTIES` | RW | Returns a list of all properties that are used by OpenVINO cache to build the hash key. | `N/A` | `N/A` |
| `ov::compilation_num_threads`/</br>`COMPILATION_NUM_THREADS` | RW | Maximum number of threads that can be used for compilation tasks. | `N/A` | `N/A` |
| `ov::num_streams`/</br>`NUM_STREAMS` | RW | Sets the per-executor stream/thread limit. Executor layout depends on mode: `AUTO` uses only the task executor; `0` runs `start_async` on the caller thread, uses a single wait executor thread, and disables the callback executor; explicit positive values use separate executors for start, wait, and callback stages, each configured with `num_streams` threads. | `AUTO/`</br>`INT` | `AUTO` |
| `ov::runtime_requirements`/</br>`RUNTIME_REQUIREMENTS` | RO | Returns a string containing the runtime requirements of the compiled model. The string can be used with `ov::compatibility_check` to check compatibility before import.</br>Throws if no requirements are available for the compiled model (for example weightless models, or Level Zero drivers older than 1.16). | `N/A` | `N/A` |
| `ov::compatibility_check`/</br>`COMPATIBILITY_CHECK` | RO | Checks whether the current runtime is compatible with a compiled model, using a requirements string passed through `ov::runtime_requirements`. | `SUPPORTED`/</br>`UNSUPPORTED`/</br>`NOT_APPLICABLE` | `NOT_APPLICABLE` |
| `ov::current_device_descriptor`/</br>`CURRENT_DEVICE_DESCRIPTOR` | RO | Returns the descriptor of the NPU device: an opaque string to pass back through `ov::compilation_device_descriptor`. Supported only when a device is present. See [Compiling for a device descriptor](#compiling-for-a-device-descriptor). | `N/A` | `N/A` |
| `ov::compilation_device_descriptor`/</br>`COMPILATION_DEVICE_DESCRIPTOR` | RW | Compiles for the device the descriptor was read from, without that device or its driver. See [Compiling for a device descriptor](#compiling-for-a-device-descriptor). | A value read from `ov::current_device_descriptor`, or empty | empty |
| `ov::optimal_number_of_infer_requests`/</br>`OPTIMAL_NUMBER_OF_INFER_REQUESTS` | RO | Returns the optimal number of inference requests to be used by the application. Depends on the platform version and on ov::hint::performance_mode. Please see the table below. | `N/A` | `N/A` |
| `ov::range_for_async_infer_requests`/</br>`RANGE_FOR_ASYNC_INFER_REQUESTS` | RO | Returns a tuple (bottom, top, step). </br> Not used by the NPU plugin. | `N/A` | `N/A` |
| `ov::range_for_streams`/</br>`RANGE_FOR_STREAMS` | RO | Returns a tuple (bottom, top).</br> Not used by the NPU plugin. | `N/A`| `N/A` |
| `ov::enable_profiling`/</br>`PERF_COUNT` | RW | Enables or disables performance counters. | `YES`/ `NO` | `NO` |
| `ov::workload_type`/</br>`WORKLOAD_TYPE` | RW | Selects the NPU workload profile for model execution. | `DEFAULT`/ `EFFICIENT`| `DEFAULT` |
| `ov::hint::performance_mode`/</br>`PERFORMANCE_HINT` | RW | Sets the performance profile used to determine default values of Tiles/DMAs/NIREQs.</br>Default values for each profile are documented below. | `THROUGHPUT`/</br>`LATENCY`/</br>`UNDEFINED` | `UNDEFINED` |
| `ov::hint::num_requests`/</br>`PERFORMANCE_HINT_NUM_REQUESTS` | RW | Sets the number of outstanding inference requests. | `[0-]` | `1` |
| `ov::hint::model_priority`/</br>`MODEL_PRIORITY` | RW | Assigns a priority for the model execution. | `LOW`/</br>`MEDIUM`/</br>`HIGH` | `MEDIUM` |
| `ov::qos`/</br>`QOS` | WO | Requests the Quality of Service (power/energy) level of the command queue used for model execution.</br>Can be set at core level, at compilation and on the compiled model at runtime. `DEFAULT` reverts to the driver/OS-selected level.</br>Setting it at core level applies only to the command queues created from that point on; already compiled models keep their current level and must be updated through `compiled_model.set_property`.</br>Available only if the driver supports the `ZE_extension_command_queue_qos` extension.</br>Not supported yet for dynamic graphs; the value is ignored for them. | `DEFAULT`/</br>`HIGH`/</br>`MEDIUM`/</br>`LOW`/</br>`UTILITY`/</br>`ECO` | `DEFAULT` |
| `ov::qos_info`/</br>`QOS_INFO` | RO | Compiled model property. Returns the effective QoS level of the command queue used for model execution and whether it was requested by the application. See `ov::QoSInfo` struct definition for details.</br>The returned level is never `DEFAULT`: when no level was requested, it reports the level the driver/OS default resolved to.</br>Available only if the driver supports the `ZE_extension_command_queue_qos` extension.</br>Not supported yet for dynamic graphs. | `N/A` | `N/A` |
| `ov::log::level`/</br>`LOG_LEVEL` | RW |  Sets the log level for NPU Plugin. An environment variable is also made available to expose logs from early initialization phase: OV_NPU_LOG_LEVEL. | `LOG_NONE`/</br>`LOG_ERROR`/</br>`LOG_WARNING`/</br>`LOG_INFO`/</br>`LOG_DEBUG`/</br>`LOG_TRACE` |  `LOG_NONE` |
| `ov::cache_dir`/</br>`CACHE_DIR` | RW | Folder path to be used by the OpenVINO cache. | Any string pointing towards a valid directory path | empty |
| `ov::cache_encryption_callbacks`/</br>`CACHE_ENCRYPTION_CALLBACKS` | WO | Encryption/Decryption functions called when exporting or reading the blob. | ov::EncryptionCallbacks structures populated with any function respecting signature `std::string(const std::string&)` for both encryption and decryption callbacks | ov::EncryptionCallbacks{nullptr, nullptr} |
| `ov::cache_mode`/</br>`CACHE_MODE` | RW | If `CACHE_DIR` has been set, then this option indicates whether or not the size of the compiled model binary object will be reduced by decoupling a portion of the weights. | `OPTIMIZE_SIZE` /</br>`OPTIMIZE_SPEED` | `OPTIMIZE_SPEED` |
| `ov::available_devices`/</br>`AVAILABLE_DEVICES` | RO | Returns the list of enumerated NPU devices. </br> NPU plugin does not currently support multiple devices. | `N/A`| `N/A` |
| `ov::device::id`/</br>`DEVICE_ID` | RW | The property for setting the required device to execute on.</br>**Note:** Besides the device index, `DEVICE_ID` also accepts a platform name known by the NPU plugin (e.g. `3720`, `5010`). In that case, the first available device matching that platform is selected.</br>If `NPU_PLATFORM` is also set, `NPU_PLATFORM` takes precedence for compilation, while `DEVICE_ID` is used only to select the device for runtime. | Device ID starts from `0` for the first device, `1` for the second device, and so on. | `0` |
| `ov::device::uuid`/</br> | RO | Returns the Universal Unique ID of the NPU device. | `N/A`| `N/A` |
| `ov::device::architecture`/</br>`DEVICE_ARCHITECTURE` | RO | Returns the platform information. | `N/A`| `N/A` |
| `ov::device::full_name`/</br>`FULL_DEVICE_NAME` | RO | Returns the full name of the NPU device. | `N/A`| `N/A` |
| `ov::device::type`/</br>`DEVICE_TYPE` | RO | Returns the type of device, discrete or integrated. | `DISCRETE` /</br>`INTEGRATED` | `N/A` |
| `ov::device::gops`/</br>`DEVICE_GOPS` | RO | Returns the Giga OPS per second count (GFLOPS or GIOPS) for a set of precisions supported by specified device. | `N/A`| `N/A` |
| `ov::device::pci_info`/</br>`DEVICE_PCI_INFO` | RO | Returns the PCI bus information of device. See PCIInfo struct definition for details | `N/A`| `N/A` |
| `ov::intel_npu::device_alloc_mem_size`/</br>`NPU_DEVICE_ALLOC_MEM_SIZE` | RO | Size of already allocated NPU DDR memory | `N/A` | `N/A` |
| `ov::intel_npu::device_total_mem_size`/</br>`NPU_DEVICE_TOTAL_MEM_SIZE` | RO | Size of available NPU DDR memory | `N/A` | `N/A` |
| `ov::intel_npu::driver_version`/</br>`NPU_DRIVER_VERSION` | RO | NPU driver version. | `N/A` | `N/A` |
| `ov::intel_npu::compiler_type`/</br>`NPU_COMPILER_TYPE` | RW | Selects the compiler type to be used | `PREFER_PLUGIN`/</br> `PLUGIN`/</br>`DRIVER`| `PREFER_PLUGIN` |
| `ov::intel_npu::compiler_version`/</br>`NPU_COMPILER_VERSION` | RO | NPU compiler version. MSB 16 bits are Major version, LSB 16 bits are Minor version | `N/A` | `N/A` |
| `ov::intel_npu::compilation_mode_params`/</br>`NPU_COMPILATION_MODE_PARAMS` | RW | Set various parameters supported by the NPU compiler. (See bellow) | `<std::string>`| `N/A` |
| `ov::intel_npu::compiler_dynamic_quantization`/</br>`NPU_COMPILER_DYNAMIC_QUANTIZATION` | RW | Enable/Disable dynamic quantization by NPU compiler | `YES` / `NO` | `N/A` |
| `ov::intel_npu::qdq_optimization`/</br>`NPU_QDQ_OPTIMIZATION` | RW | Enable/Disable additional optimizations and balances performance and accuracy for QDQ format models, quantized using ONNX Runtime | `YES` / `NO` | `NO` |
| `ov::intel_npu::qdq_optimization_aggressive`/</br>`NPU_QDQ_OPTIMIZATION_AGGRESSIVE` | RW | Enable/Disable additional optimizations to improve performance for QDQ format models, quantized using ONNX Runtime | `YES` / `NO` | `NO` |
| `ov::intel_npu::turbo`/</br>`NPU_TURBO` | RW | Set Turbo mode on/off | `YES`/ `NO`| `NO` |
| `ov::intel_npu::platform`/</br>`NPU_PLATFORM` | RW | Selects the target compilation platform. Used in offline compilation | `AUTO_DETECT`/</br>`3720`/</br>`4000`/</br>`5010`/</br>`5020`/</br>`6010` | `AUTO_DETECT` |
| `ov::intel_npu::tiles`/</br>`NPU_TILES` | RW | Sets the number of npu tiles to compile the model for | `[0-]` | `-1` |
| `ov::intel_npu::max_tiles`/</br>`NPU_MAX_TILES` | RO | Maximum number of tiles supported by the device we compile for. It will be populated by driver, if present. | `[1-6] depends on npu platform` | `[-1]` |
| `ov::intel_npu::bypass_umd_caching`/</br>`NPU_BYPASS_UMD_CACHING` | RW | Bypass the caching of compiled models in UMD. | `YES`/ `NO`| `NO` |
| `ov::intel_npu::defer_weights_load`/</br>`NPU_DEFER_WEIGHTS_LOAD` | RW | Delay loading the weights until inference is created. | `YES`/ `NO`| `NO` |
| `ov::intel_npu::run_inferences_sequentially`/</br>`NPU_RUN_INFERENCES_SEQUENTIALLY` | RW | Run inferences in async mode sequentially in the order in which they are started to optimize host scheduling. | `YES`/ `NO`| `NO` |
| `ov::intel_npu::disable_idle_memory_prunning`/</br>`NPU_DISABLE_IDLE_MEMORY_PRUNING` | RW | Enable/Disable pruning of memory during idle time. | `YES` / `NO` | `NO` |
| `ov::intel_npu::enable_strides_for`/</br>`NPU_ENABLE_STRIDES_FOR` | RW | List of input/output tensor names that should support custom strides. | Tensor names, e.g., `"input,output"` | `N/A` |
<br>

### Compiled_model properties VS Plugin properties
While NPU plugin will publish all properties which are supported by the current system configuration (by current driver and current NPU compiler), the compiled_model will publish **only** the properties which have been explicitly set prior to it's compilation and used in it's compilation (with the exception of a couple properties which are hard-required by the framework, regardless to their value).
In practice, this means that the list of properties published by compiled_model can vary, even on the same system configuration, if the model compilation parameters differ. The purpose of this is to always publish **only** the properties which have been actively used by the model compilation.
<br>

### Performance Hint: Default Number of DPU Groups / DMA Engines

The following table shows the default values for the number of Tiles and DMA Engines selected by the plugin based on the performance mode (THROUGHPUT/LATENCY) and based on the platform:

| Performance hint | NPU Platform        | Number of Tiles      |
| :---             | :---                | :---                 |
| THROUGHPUT       | 3720                | 2                    |
| THROUGHPUT       | 4000                | 2                    |
| THROUGHPUT       | 5010                | 1                    |
| THROUGHPUT       | 5020                | 1                    |
| THROUGHPUT       | 6010                | 1                    |
| LATENCY          | 3720                | 2                    |
| LATENCY          | 4000                | 4                    |
| LATENCY          | 5010                | 3                    |
| LATENCY          | 5020                | 1                    |
| LATENCY          | 6010                | 3                    |
<br>

### Performance Hint: Optimal Number of Inference Requests

The following table shows the optimal number of inference requests returned by the plugin based on the performance mode (THROUGHPUT/LATENCY) and based on the platform:

| NPU Platform        | Nr. of Inference Requests </br> THROUGHPUT  | Nr. of Inference Requests </br> LATENCY |
| :---                | :---                                        | :---                                    |
| 3720                | 4                                           | 1                                       |
| 4000                | 8                                           | 1                                       |
| 5010                | 8                                           | 1                                       |
| 5020                | 8                                           | 1                                       |
| 6010                | 8                                           | 1                                       |
<br>

### Compilation mode parameters
``ov::intel_npu::compilation_mode_params`` is an NPU-specific property that allows to control model compilation for NPU.
Note: The functionality is in experimental stage currently, can be a subject for deprecation and may be replaced with generic OV API in future OV releases.

Following configuration options are supported:

#### optimization-level
Defines a preset of optimization passes to be applied during compilation. Supported values:

| Value  | Description                                                    |
| :---   | :---                                                           | 
| 0      | Reduced subset of optimization passes. Smaller compile time.   |
| 1      | Default. Balanced performance/compile time.                    |
| 2      | Prioritize performance over compile time that may be an issue. |

#### performance-hint-override
An extension for LATENCY mode being specified using ``ov::hint::performance_mode``
Has no effect for other ``ov::hint::PerformanceMode`` hints.

Supported values:

| Value      | Description                                          |
| :---       | :---                                                 | 
| efficiency | Default. Balanced performance and power consumption. |
| latency    | Prioritize performance over power efficiency.        |

#### Usage example:
```
    map<str, str> config = {ov::intel_npu::compilation_mode_params.name(), ov::Any("optimization-level=1 performance-hint-override=latency")};
    compile_model(model, config);
```
<br>

### ov::intel_npu::max_tiles and ov::intel_npu::tiles

For on-device compilation, the plugin queries the driver for the available number of tiles and reports it through `ov::intel_npu::max_tiles`.  
`ov::intel_npu::max_tiles` is a read-only property, and it will not be listed as supported in cases where no device is present.
Note that `ov::intel_npu::max_tiles` represents the maximum number of tiles available, but the compiler may target a lower number of tiles depending on other properties. Users can set ``ov::intel_npu::tiles`` to override the number of tiles selected by the compiler based on other properties.  

When setting ``ov::intel_npu::tiles``, users must ensure that the value does not exceed ``ov::intel_npu::max_tiles``.  
Any tile count other than 1 may impact cross-device compatibility if it is not explicitly validated against the target device's `ov::intel_npu::max_tiles` value.
<br>  

### ov::intel_npu::turbo notes
NPU_TURBO usage may cause higher compile time, memory footprint, affect workload latency and compatibility issues with older NPU drivers
<br>

### ov::intel_npu::compiler_type
This property allows users to override the default compiler type selected by the plugin.  
By default, the NPU Plugin behavior corresponds to the ``PREFER_PLUGIN`` setting.  
In this mode, the integrated compiler (``Compiler-In-Plugin``) is used when all the following conditions are met:  
- The library is present
- The compiler supports the current platform ``or`` there is no platform detected (offline compilation)  
- Compatibility is maintained between the current compiler version and all drivers released for the platform ``or`` there is no platform detected (offline compilation)  
Note: On Meteor Lake (3720), when the property is set to ``PREFER_PLUGIN`` (by default), the plugin will fall back to ``Compiler-in-Driver`` because  
the compiler library integrated in the plugin may not be compatible with driver versions lower than v2565.  
Users can set ``ov::intel_npu::compiler_type`` to ``PLUGIN`` to force ``Compiler-in-Plugin``, but the blob will fail to execute on incompatible drivers.

If any condition is not met, the plugin automatically falls back to using ``Compiler-In-Driver``. With ``ov::compilation_device_descriptor`` set, it never falls back, see [Compiling for a device descriptor](#compiling-for-a-device-descriptor).  
The compiler type used to compile a model can be queried from the resulting ``CompiledModel`` by reading the ``ov::intel_npu::compiler_type`` property.  
Notes regarding on-device vs offline compilation:
- For on-device compilation with ``Compiler-In-Plugin``, the plugin queries the platform information from the driver and passes it to the compiler via the device descriptor supplied at compiler creation. With ``Compiler-In-Driver``, the driver provides the same device descriptor to the compiler on the plugin's behalf. Such compiled models are compatible with all the drivers released for that platform.
- For offline compilation, users must explicitly set the ``ov::intel_npu::platform`` property to one of the supported values (see table above).  
Setting extra properties during offline compilation may result in compiled models that cannot be executed on SKUs with fewer resources or on drivers that do not support those features.  
Example: Setting ``performance-hint-override=latency`` through ``ov::intel_npu::compilation_mode_params`` instructs the compiler to use all available resources for the given platform. If ``ov::intel_npu::max_tiles`` is not provided, the compiler falls back to a fixed lookup table embedded in the library to determine available resources, which might not be representative of all SKUs.
<br>

### ov::runtime_requirements and ov::compatibility_check

A string containing plugin-specific runtime requirements can be retrieved from a compiled model using the ``ov::runtime_requirements`` property:
```
    auto requirements = compiled_model.get_property(ov::runtime_requirements);
```
This string can later be used before import to check the compatibility of the described model with the current runtime:
```
    auto compat = core.get_property("NPU", ov::compatibility_check, {{ov::runtime_requirements.name(), requirements}});
```

> Note: `ov::runtime_requirements` is not available for every compiled model. Querying it throws for models without runtime requirements (for example weightless models, or Level Zero drivers older than 1.16); `ov::compatibility_check` returns `NOT_APPLICABLE` in those cases. Before reading the property, the application is recommended to check whether it is present in the model's list of supported properties.

Developers and contributors can find more details on how the plugin handles this data internally (the compile, export, and import flow) in [Runtime Requirements and Compatibility Check](./docs/runtime-requirements.md).
<br>

### Compiling for a device descriptor

A model can be compiled for an NPU device without the device or its driver being present, in two steps:
1. While the device is present, read its descriptor and store it:
```
    std::string descriptor = core.get_property("NPU", ov::current_device_descriptor);
```
2. Later, possibly in another process and on a system with no NPU driver, compile for it and export the blob:
```
    auto compiled_model = core.compile_model(model, "NPU", ov::compilation_device_descriptor(descriptor));
    compiled_model.export_model(blob_stream);
```

The blob is the one an on-device ``compile_model`` with the same other properties would produce on the device the descriptor was read from, except in the cases listed under the known limitations below. The descriptor selects the device only: all other properties apply as usual, e.g. adding ``ov::intel_npu::tiles(1)`` gives a blob for that device compiled for one tile.

The descriptor carries the device information the plugin hands to the compiler for on-device compilation: the PCI device ID, the maximum number of tiles and the device revision (stepping). It is opaque: store it and pass it back unchanged. The plugin keeps no state from the read, so the descriptor stays valid in another ``ov::Core`` or process. It is valid for the OpenVINO build that wrote it: another build may use a different form and reject it.

Rules:
- ``ov::current_device_descriptor`` is supported only when a device is present; ``ov::device::id`` selects the device to describe.
- A value that does not have the exact form the plugin writes, or that no device reports (a device ID of 0 or wider than 16 bits, or no tiles), is rejected, both by ``set_property`` and by ``compile_model``. An empty value means no descriptor, which is the default.
- When a descriptor is set, it is used even if a device is present: the local device is neither looked up nor bound to the compiled model, which is meant to be exported. ``ov::device::id`` is ignored for compilation. A model loaded from the OpenVINO model cache is the exception, see the known limitations below.
- ``ov::intel_npu::platform`` cannot be set together with a descriptor: as for on-device compilation, the compiler takes the platform from the device ID in the descriptor. ``AUTO_DETECT`` counts as not set.
- Only ``Compiler-In-Plugin`` can compile for a descriptor:
    - ``DRIVER`` is rejected.
    - ``PLUGIN`` is accepted for any device.
    - ``PREFER_PLUGIN`` uses ``Compiler-In-Plugin`` and never falls back to ``Compiler-In-Driver``. It is rejected for the devices an on-device compilation serves with ``Compiler-In-Driver`` (3720, and devices the plugin does not know), since the result could not match it. Set ``ov::intel_npu::compiler_type`` to ``PLUGIN`` for them: the blob then matches an on-device compilation with ``PLUGIN``.
    - Compilation fails if the compiler library is missing. A device the compiler does not support is reported by the compiler. That failure is not remembered: a later compilation with a supported descriptor works.
- ``query_model`` follows the same rules.
- ``ov::compilation_device_descriptor`` is part of the OpenVINO model cache key, so compiling one model for several descriptors with ``ov::cache_dir`` set does not mix up the cached blobs.

Known limitations:
- OpenVINO model cache: when ``ov::cache_dir`` is set, a later ``compile_model`` that finds the blob in the cache imports it for the local device, as for any cached blob. Without a device, the import fails, so the model is compiled again on every call and the cache saves no time. With a device, the compiled model is bound to the local device instead of being meant for export only.
- NPUW: the NPUW pipelines for LLMs, Flux2 and paged attention pick part of their configuration, e.g. ``NPU_TILES``, from the architecture and the maximum number of tiles of the local device, not from the descriptor. Their result can therefore differ from an on-device compilation on the described device. NPUW is used when ``NPU_USE_NPUW`` is set, and for some models also when it is not set.
- Weights separation: ``NPU_SEPARATE_WEIGHTS_VERSION=ITERATIVE`` needs the local driver, so it fails with a descriptor even when a device is present. ``ONE_SHOT``, the default with ``Compiler-In-Plugin``, works.
<br>

## Stateful models

Key ingredients to support stateful models which distinguish them from other models are:
* Implementing ReadValue and Assign operators
* Implementing Query State API (to give user an API to reset/get/set states)
* Implementing initialization for a state

More details on how OpenVINO supports stateful models can be found here: [Stateful models](https://docs.openvino.ai/2022.3/openvino_docs_OV_UG_network_state_intro.html).

The current implementation of state variables inside the NPU plugin is illustrated by the below diagram:

![High Level Design](./docs/img/stateful_models.png)

Notes on the implementation:
* One network with N inputs + K state variables + M outputs will be converted by the compiler into a model with (N+K) inputs and (M+K) outputs. State variables are represented by a set of input/output nodes. This is currently needed because the underlying software stack (driver and runtime) does not support state variables. 
* The input and output nodes corresponding to state variables have different buffers allocated through the Level Zero API.
* The content of the output buffer is copied back into the input buffer by the plugin through the use of an intermediate state buffer:
    * NPU Plugin allocates and maintains one additional state buffer which is exposed through the GetState/SetState API
    * The actual level zero input buffer for the state is updated when the inference is triggered with the content of the state buffer
    * The state buffer is updated once the inference is completed with the content of the output level zero buffer

The implementation of state variables in the NPU plugin will be improved for upcoming releases.
<br>

## Dynamic shapes
Dynamic shapes are not supported by the NPU plugin yet.
