Interface Core
==============

Core represents an OpenVINO runtime Core entity.
User applications can create several Core class instances.
In that case the device plugins will still share
underlying resources (such as OCL context) in per-device singleton.

.. code-block:: ts

   interface Core {
       new (): Core;
       addExtension(libraryPath: string): void;
       compileModel(model: Model, deviceName: string, config?: Record<string, OVAny>): Promise<CompiledModel>;
       compileModel(modelPath: string, deviceName: string, config?: Record<string, OVAny>): Promise<CompiledModel>;
       compileModelSync(model: Model, deviceName: string, config?: Record<string, OVAny>): CompiledModel;
       compileModelSync(modelPath: string, deviceName: string, config?: Record<string, OVAny>): CompiledModel;
       getAvailableDevices(): string[];
       getProperty(propertyName: string): OVAny;
       getProperty(deviceName: string, propertyName: string): OVAny;
       getVersions(deviceName: string): { [deviceName: string]: Version };
       importModel(modelTensor: Tensor, device: string, config?: Record<string, OVAny>): Promise<CompiledModel>;
       importModel(modelStream: Buffer, device: string, config?: Record<string, OVAny>): Promise<CompiledModel>;
       importModelSync(modelTensor: Tensor, device: string, config?: Record<string, OVAny>): CompiledModel;
       importModelSync(modelStream: Buffer, device: string, config?: Record<string, OVAny>): CompiledModel;
       queryModel(model: Model, deviceName: string, properties?: Record<string, OVAny>): { [key: string]: string };
       readModel(modelPath: string, weightsPath?: string): Promise<Model>;
       readModel(model: string, weights: Tensor): Promise<Model>;
       readModel(modelBuffer: Uint8Array, weightsBuffer?: Uint8Array): Promise<Model>;
       readModelSync(modelPath: string, weightsPath?: string): Model;
       readModelSync(model: string, weights: Tensor): Model;
       readModelSync(modelBuffer: Uint8Array, weightsBuffer?: Uint8Array): Model;
       setProperty(properties: Record<string, OVAny>): void;
       setProperty(deviceName: string, properties: Record<string, OVAny>): void;
   }


* **Defined in:**
  `addon.ts:48 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L48>`__


.. _nodejs-core-constructor:

Constructors
#####################

.. rubric:: constructor

.. code-block:: ts

   new (): Core;

It constructs a new ``Core`` object.

* **Returns:** :doc:`Core <./Core>`


Methods
#####################


.. rubric:: addExtension

*

   .. code-block:: ts

      addExtension(libraryPath: string): void

   Registers extensions to a Core object.

   * **Parameters:**

     - libraryPath: string

       A path to the library with ov::Extension

   * **Defined in:**
     `addon.ts:57 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L57>`__


.. rubric:: compileModel
   :name: compileModel

*

   .. code-block:: ts

      compileModel(model: Model, deviceName: string, config?: Record<string, OVAny>): Promise<CompiledModel>

   Asynchronously creates a compiled model from a source :doc:`Model <Model>` object.
   You can create as many compiled models as needed and use them
   simultaneously (up to the limitation of the hardware resources).

   * **Parameters:**

     - model: :doc:`Model <Model>`

       The :doc:`Model <Model>` object acquired from :ref:`Core.readModel <readModel>`

     - deviceName: string

       The name of a device, to which the model is loaded.

     - ``Optional``

       An object with the key-value pairs
       (property name, property value): relevant only for this load operation.

       .. code-block:: ts

          config: Record<string, OVAny>,

     - Record<string,\ :doc:`OVAny <../types/OVAny>`\>

   * **Returns:** Promise<\ :doc:`CompiledModel <CompiledModel>`\>

   * **Defined in:**
     `addon.ts:68 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L68>`__


   .. code-block:: ts

      compileModel(modelPath: string, deviceName: string, config?: Record<string, OVAny>): Promise<CompiledModel>

   Asynchronously reads a model and creates a compiled model
   from the IR/ONNX/PDPD file. This can be more efficient
   than using :ref:`Core.readModel <readModel>` + :ref:`core.compileModel(Model) <compileModel>`
   flow especially for cases when caching is enabled and a cached model is
   available. You can create as many compiled models as needed and use
   them simultaneously (up to the limitation of the hardware resources).

   * **Parameters:**

     - modelPath: string

       The path to a model.

     - deviceName: string

       The name of a device, to which a model is loaded.

     - ``Optional``

       .. code-block:: ts

          config: Record<string, OVAny>,

       An object with the key-value pairs
       (property name, property value): relevant only for this load operation.

       - Record<string, \ :doc:`OVAny <../types/OVAny>`\>

   * **Returns:** Promise<\ :doc:`CompiledModel <CompiledModel>`\>

   * **Defined in:**
     `addon.ts:87 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L87>`__


.. rubric:: compileModelSync

*

   .. code-block:: ts

      compileModelSync(model: Model, deviceName: string, config?: Record<string, OVAny>): CompiledModel

   A synchronous version of :ref:`Core.compileModel <compileModel>`.
   It creates a compiled model from a source model object.

   * **Parameters:**

     - model: :doc:`Model <Model>`
     - deviceName: string
     - ``Optional``

       .. code-block:: ts

          config: Record<string, OVAny>,

     - Record<string, \ :doc:`OVAny <../types/OVAny>`\>

   * **Returns:** :doc:`CompiledModel <CompiledModel>`

   * **Defined in:**
     `addon.ts:96 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L96>`__


   .. code-block:: ts

      compileModelSync(modelPath: string, deviceName: string, config?: Record<string, OVAny>): CompiledModel

   A synchronous version of :ref:`Core.compileModel <compileModel>`.
   It reads a model and creates a compiled model from the IR/ONNX/PDPD file.

   * **Parameters:**

     - modelPath: string
     - deviceName: string
     - ``Optional``

       .. code-block:: ts

          config: Record<string, OVAny>,

     - Record<string, \ :doc:`OVAny <../types/OVAny>`\>

   * **Returns:** :doc:`CompiledModel <CompiledModel>`

   * **Defined in:**
     `addon.ts:101 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L101>`__


.. rubric:: getAvailableDevices

*

   .. code-block:: ts

      getAvailableDevices(): string[]

   It returns a list of available inference devices.
   Core objects go over all registered plugins.

   * **Returns:** string[]

     The list of devices may include any of the following: CPU, GPU.0,
     GPU.1, NPU… If there is more than one device of a specific type, they are
     enumerated with ``.#`` suffix. Such enumerated devices can later be used
     as a device name in all Core methods, like ``compile_model``, ``query_model``,
     ``set_property`` and so on.

   * **Defined in:**
     `addon.ts:115 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L115>`__


.. rubric:: getProperty

*

   .. code-block:: ts

      getProperty(propertyName: string): OVAny

  It gets the properties dedicated to device behaviour.

   * **Parameters:**

     - propertyName: string

       A property name.

   * **Returns:**  :doc:`OVAny <../types/OVAny>`

   * **Defined in:**
     `addon.ts:120 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L120>`__

*

   .. code-block:: ts

      getProperty(deviceName: string, propertyName: string): OVAny

  It gets the properties dedicated to device behaviour.

   * **Parameters:**

     - deviceName: string

       The name of a device, the properties of which you get.

     - propertyName: string

       A property name.

   * **Returns:**  :doc:`OVAny <../types/OVAny>`

   * **Defined in:**
     `addon.ts:127 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L127>`__


.. rubric:: getVersions

*

   .. code-block:: ts

      getVersions(deviceName: string): { [deviceName: string]: Version }

   It returns information on the version of device plugins.

   * **Parameters:**

     - deviceName: string

       A device name to identify a plugin.

   * **Returns:**

     .. code-block:: ts

        { [deviceName: string]: Version }

   * **Defined in:**
     `addon.ts:132 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L132>`__


.. rubric:: importModel
   :name: importModel

*

   .. code-block:: ts

      importModel(modelStream: Buffer, device: string, config?: Record<string, OVAny>): Promise<CompiledModel>

   It asynchronously imports a previously exported compiled model.

   * **Parameters:**

     - modelStream: Buffer

       The input stream that contains a model, previously exported with the
       :ref:`CompiledModel.exportModelSync <exportModelSync>` method.

     - device: string

       The name of a device, for which you import a compiled model. Note, if the device name
       was not used to compile the original model, an exception is thrown.

     - ``Optional``

       .. code-block:: ts

          config: Record<string, OVAny>,

       An object with the key-value pairs (property name, property value): relevant only for this load operation.

       - Record<string, \ :doc:`OVAny <../types/OVAny>`\>

   * **Returns:** Promise<\ :doc:`CompiledModel <CompiledModel>`\ >

   * **Defined in:**
     `addon.ts:160 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L160>`__

   .. code-block:: ts

      importModel(
          modelTensor: Tensor,
          device: string,
          config?: Record<string, OVAny>,
      ): Promise<CompiledModel>;

   Asynchronously imports a previously exported compiled model from a Tensor.

   * **Parameters:**

     - modelTensor: :doc:`Tensor <./Tensor>`

       The tensor containing the exported compiled model data. The tensor must
       be of type ``u8`` with shape ``[byte_count]``.

     - device: string

       The name of a device, for which you import a compiled model. Note, if the
       device name was not used to compile the original model, an exception is thrown.

     - ``Optional``

       config: Record<string, OVAny>

       An object with the key-value pairs (property name, property value):
       relevant only for this load operation.

   * **Returns:** Promise<\ :doc:`CompiledModel <./CompiledModel>`\>


.. rubric:: importModelSync

*

   .. code-block:: ts

      importModelSync(modelStream: Buffer, device: string, config?: Record<string, OVAny>): CompiledModel

   A synchronous version of :ref:`Core.importModel <importModel>`.
   It imports a previously exported compiled model.

   * **Parameters:**

     - modelStream: Buffer

       The input stream that contains a model, previously exported with the
       :ref:`CompiledModel.exportModelSync <exportModelSync>` method.

     - device: string

       The name of a device, for which you import a compiled model. Note, if the device name
       was not used to compile the original model, an exception is thrown.

     - ``Optional``

       .. code-block:: ts

          config: Record<string, OVAny>,

       An object with the key-value pairs (property name, property value): relevant only for this load operation.

       - Record<string, \ :doc:`OVAny <../types/OVAny>`\>

   * **Returns:** :doc:`CompiledModel <CompiledModel>`

   * **Defined in:**
     `addon.ts:178 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L178>`__

   .. code-block:: ts

      importModelSync(
          modelTensor: Tensor,
          device: string,
          config?: Record<string, OVAny>,
      ): CompiledModel;

  A synchronous version of :ref:`Core.importModel <importModel>`. It imports a
  previously exported compiled model from a Tensor.

   * **Returns:** :doc:`CompiledModel <./CompiledModel>`

.. rubric:: queryModel

*

   .. code-block:: ts

      queryModel(model: Model, deviceName: string, properties?: Record<string, OVAny>): { [key: string]: string }

  It queries the device if it supports specified model with the specified
    properties.

   * **Parameters:**

     - model: :doc:`Model <Model>`

        The passed model to query the property.

     - deviceName: string

       The name of a device.

     - ``Optional``

        An object with the property name - property value pairs. An object with
        the key-value pairs (property name, property value).

       .. code-block:: ts

          properties: Record<string, OVAny>,

     - Record<string, \ :doc:`OVAny <../types/OVAny>`\>

   * **Returns:** [key: string]: string

   * **Defined in:**
     `addon.ts:246 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L246>`__


.. rubric:: readModel
   :name: readModel

*

   .. code-block:: ts

      readModel(modelPath: string, weightsPath?: string): Promise<Model>

    It reads models from the IR / ONNX / PDPD / TF and TFLite formats.

   * **Parameters:**

     - modelPath: string

       The path to a model in the IR / ONNX / PDPD / TF or TFLite format.

     - ``Optional``

       .. code-block:: ts

          weightsPath: string

       The path to a data file for the IR format (.bin): if the path is empty, it tries to
       read the bin file with the same name as xml and if the bin file with the same name
       was not found, it loads IR without weights.

       | For the ONNX format (.onnx), the weights parameter is not used.
       | For the PDPD format (.pdmodel), the weights parameter is not used.
       | For the TF format (.pb), the weights parameter is not used.
       | For the TFLite format (.tflite), the weights parameter is not used.

   * **Returns:** Promise<\ :doc:`Model <Model>`\ >

   * **Defined in:**
     `addon.ts:196 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L196>`__


   .. code-block:: ts

      readModel(model: string, weights: Tensor): Promise<Model>

   It reads models from the IR / ONNX / PDPD / TF and TFLite formats.

   * **Parameters:**

     - model: string

       A string with model in the IR / ONNX / PDPD / TF and TFLite format.

     - weights: Tensor

       Tensor with weights. Reading ONNX / PDPD / TF and TFLite models does
       not support loading weights from weights tensors.

   * **Returns:** Promise<\ :doc:`Model <Model>`\ >

   * **Defined in:**
     `addon.ts:204 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L204>`__


   .. code-block:: ts

      readModel(modelBuffer: Uint8Array, weightsBuffer?: Uint8Array): Promise<Model>

   It reads models from the IR / ONNX / PDPD / TF and TFLite formats.

   * **Parameters:**

     - modelBuffer: Uint8Array

       Binary data with a model in the IR / ONNX / PDPD / TF or TFLite format.

     - ``Optional``

       .. code-block:: ts

          weightsBuffer: Uint8Array

       Binary data with tensor data.

   * **Returns:**  Promise<\ :doc:`Model <Model>`\ >

   * **Defined in:**
     `addon.ts:211 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L211>`__


.. rubric:: readModelSync

*

   .. code-block:: ts

      readModelSync(modelPath: string, weightsPath?: string): Model

    A synchronous version of :ref:`Core.readModel <readModel>`. It reads models
    from the IR / ONNX / PDPD / TF and TFLite formats.

   * **Parameters:**

     - modelPath: string

     - ``Optional``

       .. code-block:: ts

          weightsPath: string

   * **Returns:** :doc:`Model <Model>`

   * **Defined in:**
     `addon.ts:216 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L216>`__


   .. code-block:: ts

      readModelSync(model: string, weights: Tensor): Model

   A synchronous version of :ref:`Core.readModel <readModel>`.
   It reads models from the IR / ONNX / PDPD / TF and TFLite formats.

   * **Parameters:**

     - model: string

     - weights: Tensor

   * **Returns:** :doc:`Model <Model>`

   * **Defined in:**
     `addon.ts:221 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L221>`__


   .. code-block:: ts

      readModelSync(modelBuffer: Uint8Array, weightsBuffer?: Uint8Array): Model

    A synchronous version of :ref:`Core.readModel <readModel>`. It reads models
    from the IR / ONNX / PDPD / TF and TFLite formats.

   * **Parameters:**

     - modelBuffer: Uint8Array
     - ``Optional``

       .. code-block:: ts

          weightsBuffer: Uint8Array

   * **Returns:**  :doc:`Model <Model>`

   * **Defined in:**
     `addon.ts:226 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L226>`__


.. rubric:: setProperty

*

   .. code-block:: ts

      setProperty(properties: Record<string, OVAny>): void

   It sets the properties.

   * **Parameters:**

     -

       .. code-block:: ts

          properties: Record<string, OVAny>,

       An object with the property name - property value pairs.

       - Record<string, \ :doc:`OVAny <../types/OVAny>`\>

   * **Returns:**  void

   * **Defined in:**
     `addon.ts:231 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L231>`__


   .. code-block:: ts

      setProperty(deviceName: string, properties: Record<string, OVAny>): void

   It sets the properties for a device.

   * **Parameters:**

     - deviceName: string
     - properties: Record<string, :doc:`OVAny <../types/OVAny>`>

       An object with the property name - property value pairs.

   * **Returns:** void

   * **Defined in:**
     `addon.ts:237 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L237>`__
