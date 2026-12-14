# Protopipe
Protopipe is the C++ tool for simulating performance and validating accuracy of the various AI scenarios.

Protopipe is built atop of [OpenCV G-API](https://github.com/opencv/opencv/wiki/Graph-API) and supports running inference through the [OpenVINO](https://github.com/openvinotoolkit/openvino) and [ONNXRuntime](https://github.com/microsoft/onnxruntime) frameworks.

## Table of Contents
* [Quick start](#quick-start)
* [How to configure](#how-to-configure)
	* [Global parameters](#global-parameters)
	* [Model parameters](#model-parameters)
    * [Graph structure](#graph-structure)
        * [Dependency Graph](#dependency-graph)
        * [Network sequence](#network-sequence)
    * [Scenario parameters](#scenario-parameters)
    * [Config example](#config-example)
* [How to run](#how-to-run)
* [Use cases](#use-cases)
	* [Measure Performance](#measure-performance)
	* [Generate Reference](#generate-reference)
	* [Validate Accuracy](#validate-accuracy)
* [How to build](#how-to-build)

## Quick start
Consider the following [Config example](#config-example) to start using Protopipe.

Learn more about available config parameters (see: [How to configure](#how-to-configure)) and explore different execution modes (see: [Use-cases](#use-cases)) for more advanced usage.

## How to configure
Protopipe uses **YAML** format file to describe the AI scenario structure and its parameters

### Global parameters
The **YAML** config starts with specifying the several global parameters:
- `model_dir` - **Optional**. Path to the models location. (**Default**: ".")
- `blob_dir` - **Optional**. Path to the models location. (**Default**: ".")
- `device_name` - **Optional**. OpenVINO device name: _CPU_, _GPU_, etc. (**Default**: _NPU_)
- `compiler_type` - **Optional**. NPU compiler type: _DRIVER_, _PLUGIN_. (**Default**: _DRIVER_)
- `log_level` - **Optional**. Log level: _NONE_, _INFO_, _DEBUG_. (**Default**: _NONE_)
- `disable_high_resolution_waitable_timer` - **Optional**. Disables high resolution timer used to perform delays on Windows. (**Default**: false)

Example:
```
model_dir:
  local: C:\workspace\models
device_name: NPU
compiler_type: PLUGIN
log_level: INFO
```
### Model parameters
#### Common parameters
- `name` or `path` - **Required**. Path to the model file.
- `framework` - **Optional**. Framework to use for inference: *onnxrt*, *openvino*. (**Default**: *openvino*)
- `input_data`, `output_data`, `metric`, `random` - **Optional**. Follow [Use-cases](#use-cases) to  learn the details.
- `reshape` - **Optional**. Set shape for input layers. For example, "input1: [1,3,224,224], input2: [1,4]" or "[1,3,224,224]" in case of one input layer.
#### OpenVINO parameters
- `priority` - **Optional**. Model priority: _HIGH_, _MEDIUM_, _LOW_. (Default: _MEDIUM_)
- `config` - **Optional**. OpenVINO Plugin specific parameters.
- `device` - **Optional**. OpenVINO device name.
- `ip` - **Optional**. Input layer precision: _FP16_, _FP32_, _U8_, _I32_, _BOOL_.
- `op` - **Optional**. Output layer precision: _FP16_, _FP32_, _U8_, _I32_, _BOOL_.
- `il` - **Optional**. Input layer layout.
- `ol` - **Optional**. Output layer layout.
- `iml` - **Optional**. Input model layout.
- `oml` - **Optional**. Output model layout.
- `clamp_outputs` - **Optional**. Clamps all model outputs to the valid range for their precision. Requires `op` to be set for it to take effect.

Examples:
```
- { name: model.xml, ip: FP16, iml: NHWC, il: NCHW }
- { name: model.xml, ip: U8, op: U8, clamp_outputs: true }
- { name: model.xml, ip: { data: FP16 }, priority: HIGH }
- { name: model.xml, device: NPU, config: { PERFORMANCE_HINT: THROUGHPUT } }
```
#### ONNXRT parameters
- `ep` - **Optional**. Specifies the parameters for particular execution provider.
- `session_options` - **Optional**. Set various session options for the ONNX Runtime.

##### Supported Execution Providers
- [OpenVINO Execution Provider](https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html)
  - `name: OV` - **Required**. Enables OpenVINO Execution Provider.
  - `device_type` - **Optional**.The device type: _NPU_U8_, _CPU_FP32_, etc.
  - `params` - **Optional**. Accepts a map of options and their corresponding values that can be passed to OV EP.

**Note**: If none of the supported execution providers are specified, the default `MLAS` will be used.

Examples:
```
- { name: model.onnx, framework: onnxrt } # Default (MLAS) EP will be used
- { name: model.onnx, framework: onnxrt, session_options: { session.disable_cpu_ep_fallback: 1 } } # Default (MLAS) EP with the sessions options will be used
- { name: model.onnx, framework: onnxrt, ep: { name: OV, device_type: NPU_U8, params: { enable_qdq_optimizer: False, model_priority: LOW } } } # OpenVINO EP will be used
```

### Graph structure
There are two ways to describe the execution graph structure in Protopipe:
1. Using [Dependency Graph](#dependency-graph) (preferable)
2. Using [Network Sequence](#network-sequence) (old)

#### Dependency Graph
The dependency graph in Protopipe is specified by:
- `op_desc` - The list of operations, every operation has the following parameters:
  - `tag` - **Required**. The unique name of operation.
  - `type` - **Optional**. The operation type: _Infer_, _CPU_, _Compound_ (**Default**: _Infer_)
  - `repeat_count` - **Optional**. Runs operation over specified number of iterations.
  - `opt_level` - **Optional**. Configures optimization level for ONNX Runtime.
- `connections` - The list of connections between operations.

Supported operation types
1. `Infer` - Performs model inference. Follow [Model parameters](#model-parameters) for the details.
2. `CPU` - Simulates CPU load by performing the busy wait during `time_in_us` amount of time in microseconds
3. `Compound` - Defines a subgraphs that consists of `Infer` and `CPU` node types

```
op_desc:
  - { tag: A, path: Model-A.xml, ip: FP16, op: FP16 }
  - { tag: B, path: Model-B.onnx, framework: onnxrt, ep: { name: OV, device_type: CPU_FP32 } }
  - { tag: C, type: CPU, time_in_us: 5000 }
  - { tag: D, path: Model-D.onnx, framework: onnxrt }
  - { tag: E, path: Model-E.xml, il: NCHW, device: NPU, config: { PEFORMANCE_HINT: LATENCY } }
  - { tag: F, path: Model-F.xml }
connections:
  - [A, C, E, F]
  - [A, B, D, F]
  - [B, F]
```
```mermaid
	graph LR;
		A-->B
		A-->C
		B-->D
		B-->F
		C-->E
		E-->F
		D-->F
```

The source **is not** reflected in graph structure, assume that all operations that don't have input connections are implicitly linked with the source, e.g for the graph above:
```mermaid
	graph LR;
		Source-->A
		A-->B
		A-->C
		B-->D
		B-->F
		C-->E
		E-->F
		D-->F
```
<ins>**Note:**</ins> The situation when all nodes don't have input connections is also possible, consider:
```
op_desc:
  - { tag: A, path: Model-A.xml }
  - { tag: B, path: Model-B.xml }
  - { tag: C, path: Model-C.xml }
```

```mermaid
	graph LR;
		Source-->A
		Source-->B
		Source-->C
```
In this case the section `connections` **can be omitted**.

<ins>**Note:**</ins> Graph must remain `DAG`, so any loops in graph are prohibited including the self-loops as well as double edges. These are examples of incorrect graphs:
```
#1: Invalid - The list must contain at least two operations to connect
- [A]
#2: Invalid - Self-loop is prohibited
- [A, A]
#3: Invalid - Loop is prohibited
- [A, B, C, A]
#4: Invalid - Double edge [B->C] is prohibited
- [A, B, C]
- [B, C]
```
**Example of repeat_count usage**
```
- op_desc:
  - { tag: A, path: Model_A.xml, ... }
  - { tag: B, path: Model_B.xml, repeat_count: 20 }
  - { tag: C, path: Model_C.xml, ... }
  connections:
    - [A, B, C]
```
This defines the following pipeline:
```mermaid
graph LR;
    A-->B
    B-->C
    B--->|20 iterations|B

```
**Example of "Compound" type operation**.
```
op_desc:
  - { tag: A, path: Model-A.xml }
  - tag: B,
    type: Compound,
    repeat_count: 10,
    op_desc:
      - { tag: D, path: Model-D.xml }
      - { tag: E, path: Model-E.xml }
      - { tag: F, path: Model-F.xml }
    connections:
      - [D, E]
      - [D, F]
  - { tag: C, path: Model-C.xml }
connections:
  - [A, B, C]
```
This defines the following pipeline:
```mermaid
graph LR;
  A[Model-A.xml]
  C[Model-C.xml]

  subgraph B[Repeats 10 iterations]
    direction LR
    D[Model-D.xml]
    E[Model-E.xml]
    F[Model-F.xml]

    D --> E
    D --> F

  end

  A --> B
  B --> C
```

#### Network Sequence
There is also a way to describe the graph by using chain-like structure:
`network` - **Required**. List or list of lists of model parameters. Follow [Model Parameters](#model-parameters) for the details.
`delay_in_us` - **Optional**. Delay between models in microseconds.

```
input_stream_list:
- network:
  - { name: A.xml, ip: FP16, il: NCHW, device: CPU }
  - [{ name: B.xml, ip: FP16, op: FP16 }, { name: C.xml, ip: FP16, op: FP16 }]
  - { name: D.xml, ip: FP16, op: FP16, config: { PEROFMRANCE_HINT: LATENCY } }
  delay_in_us: 5000
```

```mermaid
	graph LR;
	A-->Delay1;
	Delay1-->B;
    Delay1-->C;
	B-->Delay2;
	C-->Delay2;
    Delay2-->D
```

### Scenario parameters
The list of scenarios are specified by using `multi_inference` parameter, every scenario has the following parameters:
- `name` - **Optional**. The name of execution scenario.
- `input_stream_list` - **Required**. The list of the streams that will be run in parallel.

Every stream has the following execution parameters:
- `name` - **Optional**. The name of the stream.
- `iteration_count` - **Optional**. Number of iterations to execute.
- `exec_time_in_secs` - **Optional**. Execute until timeout specified.
- `frames_interval_in_ms` - **Optional**. Execution frequency of the stream (**Default**: 0 - Unbounded)
- `target_fps` - **Optional**. Execution frequency of the stream. `target_fps = 1000 / frames_interval_in_ms`. `target_fps` and `frames_interval_in_ms` are mutually exclusive and cannot be provided together.
- `target_latency_in_ms` - **Optional**. When iteration isn't finished within specified interval, the next frame will be dropped from execution. (**Default**: Disabled)
- `op_desc`/`conections` or `network` - **Required**. Execution graph structure. Follow [Graph structure](#graph-structure) for the details.
- `workload_type` - **Optional**. Configure workload type updates at runtime. `workload_type` has the following parameters:
  - `initial_value` - **Required**. Initial value for workload type. This value will be used when starting the simulation.
  - `change_to` - **Required**. A list containing the values used to update the workload type during runtime.
  - `change_interval` - **Required**. A value that represents the number of seconds or iterations depending on stream configuration (iteration_count or exec_time_in_secs is set). The workload type will be updated according to this interval value.
  - `repeat` - **Optional**. If this value is set to true and all the values in the `change_to` list were used, the values will be reiterated. If set to false or not set at all, workload type updates will stop after the last value in `change_to` list.

  Example:
    ```
    workload_type : {initial_value: Default, change_to: [Efficient, Default], change_interval: 5, repeat: true}
    ```
### Config example
Consider the following scenario that consists of two parallel streams specified on `config.yaml`:
```
model_dir:
  local: C:\workspace\models
device_name: NPU
compiler_type: PLUGIN
log_level: INFO

multi_inference:
- input_stream_list:
  - network:
    - { name: A.xml, ip: FP16, il: NCHW, device: CPU }
    - [{ name: B.xml, ip: FP16, op: FP16 }, { name: C.xml, ip: FP16, op: FP16 }]
    - { name: D.xml, ip: FP16, op: FP16, config: { PEROFMRANCE_HINT: LATENCY } }
    target_fps: 30
    exec_time_in_secs: 15
  - op_desc:
    - { tag: E, path: E.onnx, framework: onnxrt, ep: { name: OV, device_type: NPU_U8 } }
    - { tag: F, type: CPU, time_in_us: 5000 }
    - { tag: G, path: G.xml, ip: FP16, op: FP16, priority: HIGH }
    connections:
    - [E, F, G]
    target_fps: 100
    exec_time_in_secs: 15
```
- The first `stream` is defined by using [Network sequence](#network-sequence) syntax and will execute the following graph with `30` FPS cadence:
	```mermaid
	graph LR;
	A-->B;
	A-->C;
	B-->D;
	C-->D;
	```
- The second `stream` is defined by using [Dependency graph](#dependency-graph) syntax and will execute the following graph with `100` FPS cadence.
	```mermaid
	graph LR;
	E-->F;
	F-->G;
	```

Run:
```
./protopipe -cfg config.yaml --drop_frames
```
Both streams will be executed simultaneously in different threads during `15` seconds.

Output format:
```
stream 0: throughput: <number> FPS, latency: min: <number> ms, avg: <number> ms, max: <number> ms, frames dropped: <number>/<number>
stream 1: throughput: <number> FPS, latency: min: <number> ms, avg: <number> ms, max: <number> ms, frames dropped: <number>/<number>
```

## How to run
Protopipe has the following `CLI` options to configure the execution behaviour:

`--cfg <path>` - Path to configuration file.
`--drop_frames`- **Optional**. Drop frames if they come earlier than stream is completed. E.g if `stream` works with `target_fps: 10` (~`100ms` latency) but stream iteration takes `150ms` - the next iteration will be triggered only in `50ms` if option is enabled.
`--pipeline` - **Optional**. Enables pipelined execution for all scenarios/streams.
`--niter <value>` - **Optional**. Number of iterations. If specified overwrites termination criterion specified in configuration file for all scenarios/streams.
`-t <value>` - **Optional**. Time in seconds. If specified overwrites termination criterion specified in configuration file for all scenarios/streams.
`--mode <value>` - **Optional**. Execution mode: *performance*, *reference*, *validation*, *accuracy* (**Default**: *performance*)
`--reference_device <value>` - **Optional**. Reference device for accuracy mode comparison. (**Default**: *CPU*)
`--target_device <value>` - **Optional**. Target device for accuracy mode comparison. (**Default**: *NPU*)
`--exec_filter <value>` - **Optional**. Run only the scenarios that match provided string pattern.
`--inference_only` - **Optional**. Run only inference execution for every model excluding i/o data transfer (**Default**: true)

### Filtering
Sometime it's needed to run particular set of scenarios specified in config file rather than all of them.
For example consider the following config file with three scenarios specified in `scenarios.yaml`:
```
model_dir:
  local: /models/
device_name: CPU
multi_inference:
- input_stream_list:
  - network:
    - { name: A.xml }
- input_stream_list:
  - network:
    - { name: B.xml }
- input_stream_list:
  - network:
    - { name: C.xml }
```
By default all scenarios are assigned unique names according to the following `multi_inference_<number>` pattern.
E.g scenario with model `A.xml` has default name `multi_inference_0`.
Use `-exec_filter <value>` CLI option to control what scenarios from config should be executed:
```
./protopipe -cfg scenarios.yaml -niter 100 -exec_filter=".*[0-1]"
```
Only `multi_inference_0` and `multi_inference_1` scenarios will be executed.

It's also possible to overwrite the default names in config file:
```
model_dir:
  local: /models/
device_name: CPU
multi_inference:
- name: Model-A-Scenario
  input_stream_list:
  - network:
    - { name: A.xml }
- name: Model-B-Scenario
  input_stream_list:
  - network:
    - { name: B.xml }
- name: Model-C-Scenario
  input_stream_list:
  - network:
    - { name: C.xml }
```
and use them for filtering:
```
./protopipe --cfg scenarios.yaml --niter 100 --exec_filter ".*-[AB].*"
```
Only `Model-A-Scenario` and `Model-B-Scenario` scenarios will be executed.

**Note**: Protopipe uses [std::regex](https://en.cppreference.com/w/cpp/regex) rules for pattern matching.

## Use cases
Once scenario configuration is defined (see: [How to configure](#how-to-configure)) it can be used for various uses cases.
### Measure performance
`Protopipe` can report the performance statistics, consider the following run example:
```
./protopipe --cfg config.yaml --drop_frames -t 30
```
Example of output:
```
stream 0: throughput: 7.62659 FPS, latency: min: 93.804 ms, avg: 111.31 ms, max: 145.178 ms, frames dropped: 290/390
```
It might be also interesting to play with the following `CLI` options:
- `--drop_frames=false` - Disables frame drop. By default, if iteration doesn't fit into 1000 / `target_fps` latency interval, the next iteration will be skipped.
- `--inference_only=false` - Enables i/o data transfer for inference. By default only inference time is captured in performance statistics.
- `--pipeline` - Enables ***pipelined*** execution.

### Generate reference
As the prerequisite for accuracy validation it's useful to have a mechanism that provides an opportunity to generate the reference output data to compare with. In Protopipe in can be done by using the `reference` mode.
Use additional parameters to configure `reference` mode:
- `input_data` - **Required**. Path that contain input data for the model, if entity under the path is empty, input data will be generated randomly and dumped into the path specified.
- `output_data` - **Required**. Path where to dump reference output data.
- `random` - **Optional**. Initializer to generate input data randomly. (Default: ` { dist: uniform, low: 0.0, high: 255, seed: -1 }`, or `{ dist: uniform, low: 0.0, high: 2.0 }` for layers with `ip: BOOL`, so only valid `0`/`1` values are generated)

Examples:
```
random: { dist: uniform, low: -1.0, high: 1.0, seed: 4 } # specified globally for all models
multi_inference:
- input_stream_list:
  - network:
    - { name: A.xml, ip: FP16, input_data: A-inputs/, output_data: B-inputs/ }
      # overwrites global initializer for the model B.xml
    - { name: B.xml, ip: FP16, input_data: B-inputs/, output_data: B-outptus/, random: { dist: uniform, low: 0, high: 255.0 }}
```

Run `Protopipe` in `reference` mode:
```
./protopipe -cfg config.yaml -mode reference -niter 10
```
Output:
```
stream 0: Reference data has been generated for 10 iteration(s)
```

### Validate accuracy
Protopipe has the dedicated `validation` mode to perform accuracy validation. Existing configuration file can be simply extended to perform accuracy validation:

- `save_validation_outputs` - **Optional**. Accepts the path where to dump actual execution outputs. (Default: disabled)
- `metric` - **Optional**. Accuracy metric to compare actual vs reference outputs. (Default: `{ name: norm, tolerance: 0.0 }`)
- `input_data` - **Required**. Path that contain input data for the model.
- `output_data` - **Required**. Path that contain **reference** data to compare with.

**Note**: If folder is provided either for **input_data** or **output_data**, it must be in the following format:
```
input_data/
  <input_layer_name>/
    input_0.bin
	input_1.bin
	...
	input_N.bin

output_data/
  <output_layer_name>/
    output_0.bin
	output_1.bin
	...
	output_N.bin
```
**Note**: input and output data can be generated automatically by using `Protopipe` in **reference** mode. (see: [Generate reference](#generate-reference))

Examples:
```
- { name: model.xml, ip: FP16, input_data: input_data/, output_data: output_data/ }
- { name: model.xml, ip: FP16, input_data: input.bin, output_data: output.bin }
- { name: model.xml, ip: FP16, input_data: { data: input.bin }, output_data: { result: output.bin} }
```

### Supported metrics
1. L2 Norm: $$\text{Norm}(\mathbf{A}, \mathbf{B}) = \sqrt{\sum_{i,j} (A_{i,j} - B_{i,j})^2}$$
Parameters:
    - `name: norm` - **Required**. Enables L2 Norm metric.
	- `tolerance` - **Required**. If value of metric is greater than **tolerance** it will be treated as **FAIL**.
3. Cosine similarity: $$\text{Cosine}(\mathbf{A}, \mathbf{B}) = \frac{\mathbf{A} \cdot \mathbf{B}}{\| \mathbf{A} \|_2 \| \mathbf{B} \|_2}$$
Parameters:
    - `name: cosine` - **Required**. Enables cosine similarity metric.
	- `threshold` - **Required**. If value of metric is lower than **threshold** it will be treated as **FAIL**.
3. NRMSE : $$\text{NRMSE}(\mathbf{A}, \mathbf{B}) = \frac{1}{D}\sqrt{\frac{1}{N}\sum_{i=1}^N(A_i - B_i)^2}$$
Where,
$$D = \text{max}(0.001, \text{max}(A_{max}-A_{min}\text{, } B_{max}-B_{min}))$$
Parameters:
    - `name: nrmse` - **Required**. Enables nrmse metric.
	- `tolerance` - **Required**. If value of metric is greater than **tolerance** it will be treated as **FAIL**.
4. mAP (mean Average Precision) - accuracy metric for object detection models. Raw model output is decoded into detections (boxes, scores, class ids), post-processed with per-class NMS and compared against the reference detections. AP is computed with all-point (COCO/VOC2010+) interpolation and averaged over the classes present in the reference.
Parameters:
    - `name: map` - **Required**. Enables the mean Average Precision metric.
	- `map_threshold` - **Required**. If value of metric is lower than **map_threshold** it will be treated as **FAIL**.
	- `overlap_threshold` - **Optional**. IoU threshold used to match a prediction against a reference box (mAP@0.5 by default). Use `"0.5:0.95"` to average the result over IoU thresholds 0.5-0.95 with step 0.05 (mAP@0.5:0.95). (**Default**: 0.5)
	- `confidence_threshold` - **Optional**. Detections with a score lower than this value are discarded. (**Default**: 0.0)
	- `nms_threshold` - **Optional**. IoU threshold for per-class non-maximum suppression. Set to `0` to disable NMS for models with NMS-free heads (e.g. YOLOv10). (**Default**: 0.45)
	- `num_classes` - **Optional**. Number of classes. **Required** only to decode raw (not post-processed) detection outputs.
	- `box_format` - **Optional**. Box encoding of DETR-style `[N, 4]` outputs, `cxcywh` or `xyxy`. Detected from the reference output when not set: `xyxy` is only chosen when enough reference boxes have ordered corners, otherwise `cxcywh` (the DETR default) is assumed. Set it explicitly for models with only a few queries.

	Supported detection output layouts (unit dimensions are ignored):
    - `[N, 6]` - `[x1, y1, x2, y2, score, label]`, e.g. post-processed YOLOv8/YOLOv10 output of shape `[1, 300, 6]`.
    - `[N, 7]` - `[image_id, label, score, x1, y1, x2, y2]`, e.g. SSD/`DetectionOutput` of shape `[1, 1, N, 7]`.
    - `[N, num_classes + 4]` or `[num_classes + 4, N]` - raw YOLOv8-style head: `[cx, cy, w, h, class scores...]`.
    - `[N, num_classes + 5]` or `[num_classes + 5, N]` - raw YOLOv5-style head: `[cx, cy, w, h, objectness, class scores...]`.
    - `[N, 4]` boxes + `[N, num_classes]` class logits - DETR-family models (RF-DETR, RT-DETR, Deformable DETR) that emit them as two output layers, detected from the model's output shapes. The pair is merged into `[x1, y1, x2, y2, sigmoid(max logit), argmax label]` detections. Both layers must use the same `map` metric, so set it once for the whole model rather than per layer. When several DETR models run in one scenario, set `map` per model rather than globally - a global metric is shared by all of them and can't pair layers across models. DETR heads with 4, 6 or 7 classes can't be told apart from boxes or post-processed outputs by shape and are not supported.

	An output matching none of these layouts fails the run, e.g. a raw head without `num_classes`.

	Examples:
	```
	# mAP@0.5 for a post-processed detection output
	- { name: yolo.xml, ip: FP16, output_data: ref_output/, metric: { name: map, overlap_threshold: 0.5, map_threshold: 0.9 } }
	# mAP@0.5:0.95 for a raw detection output
	- { name: yolo.xml, ip: FP16, output_data: ref_output/, metric: { name: map, overlap_threshold: "0.5:0.95", map_threshold: 0.9, confidence_threshold: 0.25, nms_threshold: 0.45, num_classes: 80 } }
	# DETR-style model with separate boxes and class logits outputs
	- { name: rfdetr.xml, ip: FP16, metric: { name: map, map_threshold: 0.9, confidence_threshold: 0.5, nms_threshold: 0 } }
	```

### Example
Consider the following `config.yaml`:
```
model_dir:
  local: C:\workspace\models
device_name: NPU
compiler_type: PLUGIN
log_level: INFO

save_validation_outputs: actual-outputs/
metric: { name: norm, tolerance: 0.01 }

multi_inference:
- input_stream_list:
  - network:
    - { name: A.xml, ip: FP16, input_data: A-inputs/, output_data: A-outputs/ }
      # overwrites the global metric for the model B.xml
    - { name: B.xml, ip: FP16, input_data: B-inputs/, output_data: B-outputs/, metric: { name: norm, tolerance: 0.0 }
```

#### Two-step validation (reference + validation modes)
Use `reference` mode to generate the input random data for every model and calculate reference outputs
**Note**: If reference device is different, it can be changed in config file (`device_name`) accordingly
```
./protopipe --cfg config.yaml --mode reference -niter 10
```
Use `validation` mode to perform accuracy validation:
```
./protopipe --cfg config.yaml --mode validation -t 15
```
Example of successful validation:
```
stream 0: Validation has passed for <number> iteration(s)
```
In case of accuracy issues the output will be the following:
```
stream 0: Accuracy check failed on <number> iteration(s) (first 10):
Iteration <number>:
  Model: A, Layer: <name>, Metric: Norm{tolerance: 0.01}, Reason: <number> > 0.01;
```

#### One-step validation (accuracy mode)
Use `accuracy` mode to run inference on both reference and target devices in parallel and compare outputs directly:
```
./protopipe --cfg config.yaml --mode accuracy --reference_device CPU --target_device NPU -niter 10
```
**Note**: When `output_data` is specified, outputs will be dumped to `<path>_REFERENCE` and `<path>_TARGET` directories.

Example of successful validation:
```
stream 0: Accuracy validation passed - Ref: <number> iteration(s), Tgt: <number> iteration(s)
```
In case of accuracy issues the output will be the following:
```
stream 0: Accuracy check failed on <number> iteration(s) (first 10):
Iteration <number>:
  Model: A, Layer: <name>, Metric: Norm{tolerance: 0.01}, Reason: <number> > 0.01;
```

## How to build
### Prerequisites
1. Build OpenCV G-API with OpenVINO/ONNXRT support
- Clone and build [OpenVINO](https://github.com/openvinotoolkit/openvino) from sources
    ```
    mkdir "build" && cd "build"
    cmake ../ -DCMAKE_BUILD_TYPE=Release     ^
              -DENABLE_PLUGINS_XML=ON        ^
              -DCMAKE_INSTALL_PREFIX=install ^
              -DENABLE_DEBUG_CAPS=ON         ^
              -DENABLE_NPU_DEBUG_CAPS=ON ..

    cmake --build . --config Release --target install --parallel
    ```
- Init OpenVINO environment
    ```
     "<OpenVINO-install-dir>/setupvars.bat"
    ```
2. Build OpenCV
- Clone OpenCV repo:
    ```
    git clone https://github.com/opencv/opencv
    cd opencv && git checkout 252403bbf2
    ```
- Build OpenCV G-API:
    ```
    mkdir "build" && cd "build"
    cmake ..  -DBUILD_LIST=gapi          ^
              -DCMAKE_BUILD_TYPE=Release ^
              -DWITH_OPENVINO=ON
    cmake --build . --config Release --target opencv_gapi --parallel
    ```
    If ONNX support is needed build OpenCV G-API with ONNX support:
    ```
    mkdir "build" && cd "build"
    cmake ..  -DBUILD_LIST=gapi                             ^
              -DCMAKE_BUILD_TYPE=Release                    ^
              -DWITH_OPENVINO=ON                            ^
              -DWITH_ONNX=ON                                ^
              -DORT_INSTALL_DIR=<onnxrt-install-dir>
    cmake --build . --config Release --target opencv_gapi --parallel
    ```
### Build Protopipe inside OpenVINO
1. Build protopipe
    ```
    cd <OpenVINO-root-dir>
    mkdir "src/plugins/intel_npu/tools/protopipe/build" && cd "src/plugins/intel_npu/tools/protopipe/build"
    cmake ../ -DOpenCV_DIR=<opencv-build-dir> -DCMAKE_BUILD_TYPE=Release
    cmake --build . --config Release --target protopipe --parallel
    ```
### Standalone build
1. Build `gflags`
   ```
   git clone https://github.com/gflags/gflags
   cd gflags
   mkdir "gflags_build" && cd "gflags_build"
   cmake ../ -DCMAKE_INSTALL_PREFIX=install
   cmake --build . --config Release --target install --parallel
   ```
2. Build `Protopipe`
   ```
   mkdir "protopipe_build" && cd "protopipe_build"
   cmake <OpenVINO-dir>/src/plugins/intel_npu/tools/protopipe ^
         -DOpenCV_DIR=<opencv-build-dir>                      ^
         -Dgflags_DIR=<gflags-build-dir>

   cmake --build . --config Release --target protopipe --parallel
   ```
### Verify the installation
**Note**: Make sure `opencv_*` libraries are visible in the environment:
- Windows:
	```
	set PATH=<path-to-opencv>\build\bin\Release\;%PATH%
	```
- Linux:
	```
	export LD_LIBRARY_PATH=<path-to-opencv>/build/lib/:$LD_LIBRARY_PATH
	```
**Note**: If `OpenCV` has been build with `ONNXRT` support, all `ONNXRT` related libraries must be located in the same folder as `protopipe` executable.

Run `Protopipe` with -h flag to verify installation:
```
> protopipe.exe -h
```
Successful build will show the information about `Protopipe` CLI options:
```
protopipe [OPTIONS]

 Common options:
    -h                      Optional. Print the usage message.
    -cfg <value>            Path to the configuration file.
    -pipeline               Optional. Enable pipelined execution.
    -drop_frames            Optional. Drop frames if they come earlier than pipeline is completed.
    -mode <value>           Optional. Simulation mode: performance (default), reference, validation.
    -niter <value>          Optional. Number of iterations. If specified overwrites termination criterion for all scenarios in configuration file.
    -t <value>              Optional. Time in seconds. If specified overwrites termination criterion for all scenarios in configuration file.
    -inference_only         Optional. Run only inference execution for every model excluding i/o data transfer. Applicable only for "performance" mode. (default: true).
    -exec_filter            Optional. Run the scenarios that match provided string pattern.
```
