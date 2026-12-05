Interface Model
===============

.. code-block:: ts

   interface Model {
       clone(): Model;
       inputs: Output[];
       outputs: Output[];
       getFriendlyName(): string;
       getName(): string;
       getOps(): Node[];
       getOutputShape(index): number[];
       getOutputSize(): number;
       getOutputElementType(index): string;
       input(): Output;
       input(name): Output;
       input(index): Output;
       isDynamic(): boolean;
       output(): Output;
       output(name): Output;
       output(index): Output;
       setFriendlyName(name): void;
       reshape(partialShape: PartialShape | string,
               variablesShapes?: Record<string, PartialShape | string>): Model;
       reshape(partialShapes: Map<number | string | Output, PartialShape | string>,
               variablesShapes?: Record<string, PartialShape | string>): Model;
   }

A user-defined model read by :ref:`Core.readModel <readModel>`.
Use ``new ov.PartialShape(...)`` or a shape string to specify dynamic
dimensions when reshaping.

* **Defined in:**
  `addon.ts:253 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L253>`__


Properties
#####################


.. rubric:: inputs

*

   .. code-block:: ts

      inputs: Output[]

   -  **Defined in:**
      `addon.ts:359 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L359>`__

.. rubric:: outputs


*

   .. code-block:: ts

      outputs: Output[]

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

      getOutputShape(): number[]

   It returns the shape of the element at the specified index.

   * **Returns:** number[]

   * **Defined in:**
     `addon.ts:283 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L283>`__


.. rubric:: getOutputSize

*

   .. code-block:: ts

      getOutputSize(): number[]

   It returns the number of the model outputs.

   * **Returns:** number[]

   * **Defined in:**
     `addon.ts:287 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L287>`__

.. rubric:: getOutputElementType
   :name: getOutputElementType

*

   .. code-block:: ts

      getOutputElementType(index): string;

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

     - ``Optional``

       .. code-block:: ts

          name: string

       The tensor name.

   * **Returns:**  :doc:`Output <Output>`

   * **Defined in:**
     `addon.ts:302 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L302>`__


   .. code-block:: ts

      input(index: number): Output

   It gets the input of the model identified by the index.

   * **Parameters:**

     - ``Optional``

       .. code-block:: ts

          index: number

       The index of the input.

   * **Returns:**  :doc:`Output <Output>`

   * **Defined in:**
     `addon.ts:307 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L307>`__


.. rubric:: isDynamic

*

   .. code-block:: ts

      isDynamic(): boolean

   Returns true if any operation in the model has a dynamic shape.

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

      output(name): Output

   It gets the output of the model identified by the tensor name.

   * **Parameters:**

     - ``Optional``

       .. code-block:: ts

          name: string

   * **Returns:**  :doc:`Output <Output>`

   * **Defined in:**
     `addon.ts:322 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L322>`__


   .. code-block:: ts

      output(index): Output

   It gets the output of the model identified by the index.

   * **Parameters:**

     - ``Optional``

       .. code-block:: ts

          index: number

   * **Returns:**  :doc:`Output <Output>`

   * **Defined in:**
     `addon.ts:327 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L327>`__


.. rubric:: setFriendlyName
   :name: setFriendlyName

*

   .. code-block:: ts

      setFriendlyName(name): void

   Sets a friendly name for the model. This does not overwrite the unique
   model name and is retrieved via :ref:`Model.getFriendlyName <getFriendlyName>`.
   Mainly used for debugging.

   * **Parameters:**

     - name: string

   * **Returns:** void

   * **Defined in:**
     `addon.ts:334 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L334>`__


.. rubric:: getOps

.. code-block:: ts

   getOps(): Node[];

Returns the model's operations as :doc:`Node <./Node>` objects.
The returned list is not guaranteed to be in topological order.

* **Returns:** Node[]

.. rubric:: reshape

.. code-block:: ts

   reshape(
       partialShape: PartialShape | string,
       variablesShapes?: Record<string, PartialShape | string>,
   ): Model;

Reshapes a single-input model in place. ``partialShape`` is a
:doc:`PartialShape <./PartialShape>` or its string representation.

.. code-block:: ts

   reshape(
       partialShapes: Map<number | string | Output, PartialShape | string>,
       variablesShapes?: Record<string, PartialShape | string>,
   ): Model;

Reshapes selected inputs. Map keys may be input indices, input tensor names,
or the model's :doc:`Output <./Output>` port objects. Values are partial shapes
or shape strings. Use a JavaScript ``Map``, not a plain object.

The optional ``variablesShapes`` object maps state variable identifiers to
new shapes. Both overloads return the same model. Compile the model after
reshaping; existing compiled models are not updated by this operation.

* **Returns:** :doc:`Model <./Model>`

.. code-block:: ts

   model.reshape("[1,3,224,224]");
   model.reshape(new Map([[model.input(0), "[1,3,112,112]"]]));