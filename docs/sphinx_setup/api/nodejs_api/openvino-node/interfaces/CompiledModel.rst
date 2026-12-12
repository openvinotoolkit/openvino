Interface CompiledModel
=======================

.. code-block:: ts

   interface CompiledModel {
       inputs: Output[];
       outputs: Output[];
       getProperty(propertyName): OVAny;
       createInferRequest(): InferRequest;
       exportModelSync(): Buffer;
       input(): Output;
       input(index): Output;
       input(name): Output;
       output(): Output;
       output(index): Output;
       output(name): Output;
       setProperty(properties: Record<string, OVAny>): void;
   }

CompiledModel represents a model that is compiled for a specific device by applying
multiple optimization transformations, then mapping to compute kernels.

* **Defined in:**
  `addon.ts:383 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L383>`__


Properties
#####################


.. rubric:: inputs

*

   .. code-block:: ts

      inputs: Output []

   It gets all inputs of a compiled model.

   -  **Defined in:**
      `addon.ts:390 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L390>`__


.. rubric:: outputs

*

   .. code-block:: ts

      outputs: Output []

   It gets all outputs of a compiled model.

   -  **Defined in:**
      `addon.ts:392 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L392>`__


Methods
#####################


.. rubric:: getProperty
   :name: getProperty

*

   .. code-block:: ts

      getProperty(propertyName): OVAny

   It gets the property for the current compiled model.

   * **Parameters:**

     - propertyName: string

       A string to get the property value.

   * **Returns:**  :doc:`OVAny <../types/OVAny>`

   * **Defined in:**
     `addon.ts:398 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L398>`__



.. rubric:: createInferRequest
   :name: createInferRequest

*

   .. code-block:: ts

      createInferRequest(): InferRequest

   It creates an inference request object used to infer the compiled model.

   * **Returns:** :doc:`InferRequest <InferRequest>`

   -  **Defined in:**
      `addon.ts:403 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L403>`__


.. rubric:: exportModelSync
   :name: exportModelSync

*

   .. code-block:: ts

      exportModelSync(): Buffer

   Exports compiled model bytes. Import them using ``core.importModel()`` or
   ``core.importModelSync()`` on the device used for compilation.

   * **Returns:** Buffer

   -  **Defined in:**
      `addon.ts:410 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L410>`__


.. rubric:: input

*

   .. code-block:: ts

      input(): Output

   It gets a single input of a compiled model. If a model has more than one input,
   this method throws an exception.

   * **Returns:** :doc:`Output <Output>`

     A compiled model input.

   * **Defined in:**
     `addon.ts:434 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L434>`__


   .. code-block:: ts

      input(index): Output

   It gets input of a compiled model identified by an index.

   * **Parameters:**

     - index: number

       An input tensor index.

   * **Returns:** :doc:`Output <Output>`

     A compiled model input.

   * **Defined in:**
     `addon.ts:440 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L440>`__


   .. code-block:: ts

      input(name): Output

   It gets input of a compiled model identified by an index.

   * **Parameters:**

     - name: string

       An input tensor name.

   * **Returns:** :doc:`Output <Output>`

     A compiled model input.

   * **Defined in:**
     `addon.ts:446 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L446>`__


.. rubric:: output

*

   .. code-block:: ts

      output(): Output

   It gets a single output of a compiled model. If a model has more than one output, this method throws an exception.

   * **Returns:**  :doc:`Output <Output>`

     A compiled model output.

   * **Defined in:**
     `addon.ts:416 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L416>`__


   .. code-block:: ts

      output(index): Output

   It gets output of a compiled model identified by an index.

   * **Parameters:**

     -

       .. code-block:: ts

          index: number

       An output tensor index.

   * **Returns:**  :doc:`Output <Output>`

     A compiled model output.

   * **Defined in:**
     `addon.ts:422 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L422>`__


   .. code-block:: ts

      output(name): Output

   It gets output of a compiled model identified by a tensorName.

   * **Parameters:**

     -

       .. code-block:: ts

          name: string

       An output tensor name.

   * **Returns:**  :doc:`Output <Output>`

     A compiled model output.

   * **Defined in:**
     `addon.ts:428 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L428>`__


.. rubric:: setProperty
   :name: setProperty

*

   .. code-block:: ts

      setProperty(properties: Record<string, OVAny>): void

   It sets properties for the current compiled model. Properties can be retrieved via
   :ref:`CompiledModel.getProperty <getProperty>`

   * **Parameters:**

     -

       .. code-block:: ts

          properties: Record<string, OVAny>,

       An object with the key-value pairs (property name, property value).

   * **Returns:**  void

   * **Defined in:**
     `addon.ts:453 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L453>`__
