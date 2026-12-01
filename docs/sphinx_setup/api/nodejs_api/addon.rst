Property addon
===================

.. meta::
   :description: Explore the modules of openvino-node in Node.js API and their implementation
                 in Intel® Distribution of OpenVINO™ Toolkit.

.. toctree::
   :maxdepth: 3
   :hidden:

   element <./openvino-node/enums/element>
   resizeAlgorithm <./openvino-node/enums/resizeAlgorithm>
   AsyncInferQueue <./openvino-node/interfaces/AsyncInferQueue>
   AsyncInferQueueCallback <./openvino-node/types/AsyncInferQueueCallback>
   CompiledModel <./openvino-node/interfaces/CompiledModel>
   Core <./openvino-node/interfaces/Core>
   InferRequest <./openvino-node/interfaces/InferRequest>
   InputInfo <./openvino-node/interfaces/InputInfo>
   InputModelInfo <./openvino-node/interfaces/InputModelInfo>
   InputTensorInfo <./openvino-node/interfaces/InputTensorInfo>
   Model <./openvino-node/interfaces/Model>
   Node <./openvino-node/interfaces/Node>
   Output <./openvino-node/interfaces/Output>
   OutputInfo <./openvino-node/interfaces/OutputInfo>
   OutputTensorInfo <./openvino-node/interfaces/OutputTensorInfo>
   OVAny <./openvino-node/types/OVAny>
   PartialShape <./openvino-node/interfaces/PartialShape>
   PrePostProcessor <./openvino-node/interfaces/PrePostProcessor>
   PreProcessSteps <./openvino-node/interfaces/PreProcessSteps>
   Tensor <./openvino-node/interfaces/Tensor>
   Version <./openvino-node/interfaces/Version>
   Dimension <./openvino-node/types/Dimension>
   elementTypeString <./openvino-node/types/elementTypeString>
   SupportedTypedArray <./openvino-node/types/SupportedTypedArray>

The **openvino-node** package exports ``addon`` which contains the following properties:

.. rubric:: Interface NodeAddon

.. code-block:: ts

   export interface NodeAddon {
       Core: Core;
       Model: Model;
       CompiledModel: CompiledModel;
       Tensor: Tensor;
       InferRequest: InferRequest;
       Output: Output;
       PartialShape: PartialShape;
       AsyncInferQueue: AsyncInferQueue;

       preprocess: {
           resizeAlgorithm: typeof resizeAlgorithm;
           PrePostProcessor: PrePostProcessor;
       };
       saveModelSync(model: Model, path: string, compressToFp16?: boolean): void;
       getOpenvinoVersion(): Version;
       element: typeof element;
       resizeAlgorithm: typeof resizeAlgorithm;
   }

* **Defined in:**
  `addon.ts:789 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L789>`__


Properties
#####################

.. rubric:: Core

*

   .. code-block:: ts

      Core: Core;

   Creates a runtime core for loading and compiling models.

   * **Type declaration:**

     - :doc:`Core <./openvino-node/interfaces/Core>` and its
       :ref:`constructor <nodejs-core-constructor>`.

   * **Defined in:**
     `addon.ts:48 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L48>`__

.. rubric:: Model

*

   .. code-block:: ts

      Model: Model;

   A model graph loaded with ``core.readModel()`` or ``core.readModelSync()``.

   * **Type declaration:** :doc:`Model <./openvino-node/interfaces/Model>`

   * **Defined in:**
     `addon.ts:253 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L253>`__

.. rubric:: CompiledModel

*

   .. code-block:: ts

      CompiledModel: CompiledModel;

   A device-ready model obtained by compiling or importing it through ``Core``.

   * **Type declaration:** :doc:`CompiledModel <./openvino-node/interfaces/CompiledModel>`

   * **Defined in:**
     `addon.ts:383 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L383>`__

.. rubric:: Tensor

*

   .. code-block:: ts

      Tensor: Tensor;

   Creates tensors for input/output data, with allocated or supplied storage.

   * **Type declaration:**

     - :doc:`Tensor <./openvino-node/interfaces/Tensor>` and its
       :ref:`constructors <nodejs-tensor-constructors>`.

   * **Defined in:**
     `addon.ts:466 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L466>`__

.. rubric:: InferRequest

*

   .. code-block:: ts

      InferRequest: InferRequest;

   Runs inference synchronously or asynchronously. Create one with a compiled
   model's ``createInferRequest()``.

   * **Type declaration:** :doc:`InferRequest <./openvino-node/interfaces/InferRequest>`

   * **Defined in:**
     `addon.ts:541 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L541>`__

.. rubric:: Output

*

   .. code-block:: ts

      Output: Output;

   A model input or output port: tensor name, shape, and partial shape.

   * **Type declaration:** :doc:`Output <./openvino-node/interfaces/Output>`

   * **Defined in:**
     `addon.ts:662 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L662>`__

.. rubric:: PartialShape

*

   .. code-block:: ts

      PartialShape: PartialShape;

   Creates a shape with static or dynamic dimensions.

   * **Type declaration:**

     - :doc:`PartialShape <./openvino-node/interfaces/PartialShape>` and its
       :ref:`constructor <nodejs-partial-shape-constructor>`.

   * **Defined in:**
     `addon.ts:707 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L707>`__

.. rubric:: AsyncInferQueue

*

   .. code-block:: ts

      AsyncInferQueue: AsyncInferQueue;

   Creates a pool of inference requests with asynchronous submission and a
   shared completion callback.

   * **Type declaration:** :doc:`AsyncInferQueue <./openvino-node/interfaces/AsyncInferQueue>`

   * **Defined in:**
     `addon.ts:734 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L734>`__

.. rubric:: preprocess

*

   .. code-block:: ts

      preprocess: {
          resizeAlgorithm: typeof resizeAlgorithm;
          PrePostProcessor: PrePostProcessor;
      };

   Builds preprocessing and postprocessing pipelines.

   * **Type declaration:**

     - resizeAlgorithm: typeof :doc:`resizeAlgorithm <./openvino-node/enums/resizeAlgorithm>`
     - PrePostProcessor: :doc:`PrePostProcessor <./openvino-node/interfaces/PrePostProcessor>`
       and its :ref:`constructor <nodejs-pre-post-processor-constructor>`.

   * **Defined in:**

     - ``resizeAlgorithm``:
       `addon.ts:783 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L783>`__
     - ``PrePostProcessor``:
       `addon.ts:700 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L700>`__

.. rubric:: element

*

   .. code-block:: ts

      element: typeof element;

   Element types for tensors and preprocessing, such as ``f32`` and ``u8``.

   * **Type declaration:** typeof :doc:`element <./openvino-node/enums/element>`

   * **Defined in:**
     `addon.ts:769 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L769>`__

.. rubric:: resizeAlgorithm

*

   .. code-block:: ts

      resizeAlgorithm: typeof resizeAlgorithm;

   Resize methods for preprocessing, also available under
   ``preprocess.resizeAlgorithm``.

   * **Type declaration:** typeof :doc:`resizeAlgorithm <./openvino-node/enums/resizeAlgorithm>`

   * **Defined in:**
     `addon.ts:783 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L783>`__

Methods
#####################

.. rubric:: getOpenvinoVersion

*

   .. code-block:: ts

      getOpenvinoVersion(): Version;

   Returns version information for the OpenVINO core binary actually loaded by
   the addon. This can differ from the version in the npm package's ``package.json``.

   * **Returns:** :doc:`Version <./openvino-node/interfaces/Version>`

   * **Defined in:**
     `addon.ts:828 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L828>`__

.. rubric:: saveModelSync

*

   .. code-block:: ts

      saveModelSync(model: Model, path: string, compressToFp16?: boolean): void;


   This method saves a model to IR (xml and bin files), applying all
   necessary transformations that are usually added during model conversion.
   Particularly, weights are compressed to FP16 by default, and debug information
   in model nodes is cleaned up.

   * **Parameters:**

     - model: :doc:`Model <openvino-node/interfaces/Model>`

       A model which will be converted to IR and saved.

     - path: string

       A path for saving the model.

     - ``Optional``

       - compressToFp16: boolean

         Compression of weights to FP16 floating point precision. The default value is `true` .

   * **Returns:**  void

   * **Defined in:**
     `addon.ts:817 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L817>`__
