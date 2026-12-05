Interface PrePostProcessor
==========================

.. code-block:: ts

   interface PrePostProcessor {
       new (model: Model): PrePostProcessor;
       build(): PrePostProcessor;
       input(idxOrTensorName?: number | string): InputInfo;
       output(idxOrTensorName?: number | string): OutputInfo;
   }

* **Defined in:**
  `addon.ts:700 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L700>`__


.. _nodejs-pre-post-processor-constructor:

Constructors
#####################

.. rubric:: constructor

.. code-block:: ts

   new (model: Model): PrePostProcessor;

Creates a processor with ``new ov.preprocess.PrePostProcessor(model)``.

* **Parameters:**

  - model: :doc:`Model <./Model>`

    The model for which preprocessing and postprocessing are configured.

* **Returns:** :doc:`PrePostProcessor <./PrePostProcessor>`


Methods
#####################


.. rubric:: build

*

   .. code-block:: ts

      build(): PrePostProcessor

   Applies preprocessing and postprocessing to the model supplied to the
   constructor. Continue using that model when compiling for inference.

   * **Returns:** :doc:`PrePostProcessor <./PrePostProcessor>`

   .. code-block:: ts

      const processor = new ov.preprocess.PrePostProcessor(model);
      processor.input().tensor().setElementType(ov.element.u8);
      processor.build();
      const compiledModel = core.compileModelSync(model, "CPU");

   * **Defined in:**
     `addon.ts:702 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L702>`__


.. rubric:: input

*

   .. code-block:: ts

      input(idxOrTensorName?): InputInfo

   * * **Parameters:**

     - ``Optional``

     .. code-block:: ts

        idxOrTensorName: string|number

   * **Returns:**  :doc:`InputInfo <InputInfo>`

   * **Defined in:**
     `addon.ts:703 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L703>`__

.. rubric:: output

*

   .. code-block:: ts

      output(idxOrTensorName?): OutputInfo

   * **Parameters:**

   - ``Optional``

     .. code-block:: ts

        idxOrTensorName: string|number

   * **Returns:**  :doc:`OutputInfo <OutputInfo>`

   * **Defined in:**
     `addon.ts:704 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L704>`__
