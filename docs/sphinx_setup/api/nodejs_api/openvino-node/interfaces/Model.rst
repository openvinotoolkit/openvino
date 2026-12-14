Interface Model
===============

.. code-block:: ts

   interface Model {
      new (): Model;
      clone(): Model;
      inputs: Output[];
      outputs: Output[];
      getFriendlyName(): string;
      getName(): string;
      getOps(): Node[];
      getOutputShape(index: number): number[];
      getOutputSize(): number;
      getOutputElementType(index: number): string;
      input(): Output;
      input(name: string): Output;
      input(index: number): Output;
      isDynamic(): boolean;
      output(): Output;
      output(name: string): Output;
      output(index: number): Output;
      setFriendlyName(name: string): void;
      reshape(partialShape: PartialShape | string,
            variablesShapes?: Record<string, PartialShape | string>): Model;
      reshape(partialShapes: Map<number | string | Output, PartialShape | string>,
            variablesShapes?: Record<string, PartialShape | string>): Model;
   }

* **Defined in:**
  `addon.ts:253 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L253>`__

Constructors
#####################

.. code-block:: ts

    new (): Model;

It constructs a default ``Model`` object. Use :ref:`Core.readModel <readModel>`
to read ``Model`` from supported file format.


Properties
#####################


.. rubric:: inputs

*

   .. code-block:: ts

      inputs: Output[]

   It gets all the model inputs as an array.

   -  **Defined in:**
      `addon.ts:359 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L359>`__

.. rubric:: outputs


*

   .. code-block:: ts

      outputs: Output[]

   It gets all the model outputs as an array.

   -  **Defined in:**
      `addon.ts:363 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L363>`__


Methods
#####################

.. rubric:: clone
   :name: clone

*

   .. code-block:: ts

      clone(): Model;

   It returns a cloned model.

   * **Returns:** :doc:`Model <Model>`

   * **Defined in:**
     `addon.ts:262 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L262>`__


.. rubric:: getFriendlyName
   :name: getFriendlyName

*

   .. code-block:: ts

      getFriendlyName(): string

   It gets the friendly name for a model. If a friendly name is not set
   via :ref:`Model.setFriendlyName <setFriendlyName>`, a unique model name is returned.

   * **Returns:** string

     A string with a friendly name of the model.

   * **Defined in:**
     `addon.ts:268 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L268>`__


.. rubric:: getName

*

   .. code-block:: ts

      getName(): string

   It gets the unique name of the model.

   * **Returns:** string

     A string with the name of the model.

   * **Defined in:**
     `addon.ts:273 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L273>`__


.. rubric:: getOutputShape

*

   .. code-block:: ts

      getOutputShape(index: number): number[]

   It returns the shape of the element at the specified index.

   * **Parameters:**

     - index: number

       The index of the element.

   * **Returns:** number[]

   * **Defined in:**
     `addon.ts:283 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L283>`__


.. rubric:: getOutputSize

*

   .. code-block:: ts

      getOutputSize(): number

   It returns the number of the model outputs.

   * **Returns:** number

   * **Defined in:**
     `addon.ts:287 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L287>`__

.. rubric:: getOutputElementType
   :name: getOutputElementType

*

   .. code-block:: ts

      getOutputElementType(index: number): string;

   It gets the element type of a specific output of the model.

   * **Parameters:**

     -

       .. code-block:: ts

          index: number

       The index of the output.

   * **Returns:** string

   * **Defined in:**
     `addon.ts:292 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L292>`__


.. rubric:: input

*

   .. code-block:: ts

      input(): Output

   It gets the input of the model. If a model has more than one input,
   this method throws an exception.

   * **Returns:**  :doc:`Output <Output>`

   * **Defined in:**
     `addon.ts:297 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L297>`__


   .. code-block:: ts

      input(name: string): Output

   It gets the input of the model identified by the tensor name.

   * **Parameters:**

       - name: string

       The tensor name.

   * **Returns:**  :doc:`Output <Output>`

   * **Defined in:**
     `addon.ts:302 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L302>`__


   .. code-block:: ts

      input(index: number): Output

   It gets the input of the model identified by the index.

   * **Parameters:**

       - index: number

       The index of the input.

   * **Returns:**  :doc:`Output <Output>`

   * **Defined in:**
     `addon.ts:307 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L307>`__


.. rubric:: isDynamic

*

   .. code-block:: ts

      isDynamic(): boolean

   It returns true if any of the op's defined in the model contains a partial
   shape.

   * **Returns:**  boolean

   * **Defined in:**
     `addon.ts:312 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L312>`__


.. rubric:: output

*

   .. code-block:: ts

      output(): Output

   It gets the output of the model.
   If a model has more than one output, this method throws an exception.

   * **Returns:**  :doc:`Output <Output>`

   * **Defined in:**
     `addon.ts:317 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L317>`__


.. rubric:: output

*

   .. code-block:: ts

      output(name: string): Output

   It gets the output of the model identified by the tensor name.

   * **Parameters:**

      - name: string

            The tensor name.

   * **Returns:**  :doc:`Output <Output>`

   * **Defined in:**
     `addon.ts:322 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L322>`__


   .. code-block:: ts

      output(index: number): Output

   It gets the output of the model identified by the index.

   * **Parameters:**

          - index: number

             The index of the input.

   * **Returns:**  :doc:`Output <Output>`

   * **Defined in:**
     `addon.ts:327 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L327>`__


.. rubric:: setFriendlyName
   :name: setFriendlyName

*

   .. code-block:: ts

      setFriendlyName(name: string): void

   Sets a friendly name for the model. This does not overwrite the unique
   model name and is retrieved via :ref:`Model.getFriendlyName <getFriendlyName>`.
   Mainly used for debugging.

   * **Parameters:**

     - name: string

          The string to set as the friendly name.

   * **Returns:** void

   * **Defined in:**
     `addon.ts:334 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L334>`__


.. rubric:: getOps

.. code-block:: ts

   getOps(): Node[];

It returns the operators(nodes) in the model.

* **Returns:** An array of :doc:`Node <./Node>` objects.

.. rubric:: reshape

.. code-block:: ts

   reshape(
       partialShape: PartialShape | string,
       variablesShapes?: Record<string, PartialShape | string>,
   ): Model;

Reshapes model input.

* **Parameters:**

   - partialShape: :doc:`PartialShape <./PartialShape>` | string

      The :doc:`PartialShape <./PartialShape>` object or its string representation
      to reshape the model input.

   - variablesShapes: Record<string, PartialShape | string>, optional

      New shapes for variables.

.. code-block:: ts

   reshape(
       partialShapes: Map<number | string | Output, PartialShape | string>,
       variablesShapes?: Record<string, PartialShape | string>,
   ): Model;

Reshapes model inputs.

* **Parameters:**

   - partialShapes: Map<number | string | :doc:`Output <./Output>`, PartialShape | string>

      A Map with partial shapes.

   - key: number | string | :doc:`Output <./Output>`

      The key is a model input index, tensor name or :doc:`Output <./Output>` object.

   - value: :doc:`PartialShape <./PartialShape>` | string

      The value is a :doc:`PartialShape <./PartialShape>` or a string representation
      of :doc:`PartialShape <./PartialShape>`.

   - variablesShapes: Record<string, PartialShape | string>, optional

      New shapes for variables.

* **Returns:** :doc:`Model <./Model>`
