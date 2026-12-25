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

   * **Type declaration:**

     - :doc:`Core <./openvino-node/interfaces/Core>` and its
       :ref:`constructor <nodejs-core-constructor>`.

   * **Defined in:**
     `addon.ts:48 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L48>`__

.. rubric:: Model

*

   .. code-block:: ts

      Model: Model;

   * **Type declaration:** :doc:`Model <./openvino-node/interfaces/Model>`

   * **Defined in:**
     `addon.ts:253 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L253>`__

.. rubric:: CompiledModel

*

   .. code-block:: ts

      CompiledModel: CompiledModel;

   * **Type declaration:** :doc:`CompiledModel <./openvino-node/interfaces/CompiledModel>`

   * **Defined in:**
     `addon.ts:383 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L383>`__

.. rubric:: Tensor

*

   .. code-block:: ts

      Tensor: Tensor;

   * **Type declaration:**

     - :doc:`Tensor <./openvino-node/interfaces/Tensor>` and its
       :ref:`constructors <nodejs-tensor-constructors>`.

   * **Defined in:**
     `addon.ts:466 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L466>`__

.. rubric:: InferRequest

*

   .. code-block:: ts

      InferRequest: InferRequest;

   * **Type declaration:** :doc:`InferRequest <./openvino-node/interfaces/InferRequest>`

   * **Defined in:**
     `addon.ts:541 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L541>`__

.. rubric:: Output

*

   .. code-block:: ts

      Output: Output;

   * **Type declaration:** :doc:`Output <./openvino-node/interfaces/Output>`

   * **Defined in:**
     `addon.ts:662 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L662>`__

.. rubric:: PartialShape

*

   .. code-block:: ts

      PartialShape: PartialShape;

   * **Type declaration:**

     - :doc:`PartialShape <./openvino-node/interfaces/PartialShape>` and its
       :ref:`constructor <nodejs-partial-shape-constructor>`.

   * **Defined in:**
     `addon.ts:707 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L707>`__

.. rubric:: AsyncInferQueue

*

   .. code-block:: ts

      AsyncInferQueue: AsyncInferQueue;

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

   * **Type declaration:** typeof :doc:`element <./openvino-node/enums/element>`

   * **Defined in:**
     `addon.ts:769 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L769>`__

.. rubric:: resizeAlgorithm

*

   .. code-block:: ts

      resizeAlgorithm: typeof resizeAlgorithm;

   * **Type declaration:** typeof :doc:`resizeAlgorithm <./openvino-node/enums/resizeAlgorithm>`

   * **Defined in:**
     `addon.ts:783 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L783>`__

Methods
#####################

.. rubric:: getOpenvinoVersion

*

   .. code-block:: ts

      getOpenvinoVersion(): Version;

   It returns the version of the underlying OpenVINO core binary that is
   actually executing, which can differ from the ``version`` field declared in
   the package's ``package.json``.

   Use ``String(version)``, a template literal or ``version.toString()`` to print a
   formatted, multi-line representation. See :doc:`Version <./openvino-node/interfaces/Version>`.

   * **Returns:** :doc:`Version <./openvino-node/interfaces/Version>`

   * **Defined in:**
     `addon.ts:828 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L828>`__

.. rubric:: saveModelSync

*

   .. code-block:: ts

      saveModelSync(model: Model, path: string, compressToFp16?: boolean): void;


   It saves a model into IR files (xml and bin). Floating point weights are
   compressed to FP16 by default. This method saves a model to IR applying all
   necessary transformations that are usually applied in model conversion flow
   provided by mo tool. Particularly, floating point weights are compressed to
   FP16, debug information in model nodes are cleaned up, etc.

   * **Parameters:**

     - model: :doc:`Model <openvino-node/interfaces/Model>`

      The model which will be converted to IR representation and saved.

     - path: string

      The path for saving the model.

     - ``Optional``

       - compressToFp16: boolean

         Whether to compress floating point weights to FP16. Default is set to ``true``.

   * **Returns:**  void

   * **Defined in:**
     `addon.ts:817 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L817>`__
