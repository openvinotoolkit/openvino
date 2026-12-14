Interface Tensor
=====================

.. code-block:: ts

   interface Tensor {
       new (type: element | elementTypeString, shape: number[]): Tensor;
       new (type: element | elementTypeString, shape: number[],
            tensorData: SupportedTypedArray): Tensor;
       new (tensorData: string[]): Tensor;
       data: SupportedTypedArray;
       getElementType(): element;
       getData(): SupportedTypedArray;
       getShape(): number[];
       getSize(): number;
       isContinuous(): boolean;
       setShape(shape: number[]): void;
       copyTo(tensor: Tensor): void;
   }

The ``Tensor`` is a lightweight class that represents data used for
inference.

The tensor memory is shared with the ``TypedArray``. The responsibility for
maintaining a reference to the ``TypedArray`` lies with the user. Any action
performed on the ``TypedArray`` will be reflected in this tensor memory.

* **Defined in:**
  `addon.ts:466 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L466>`__


.. _nodejs-tensor-constructors:

Constructors
#####################

.. rubric:: constructor

.. code-block:: ts

   new (type: element | elementTypeString, shape: number[]): Tensor;

It constructs a tensor using the element type and shape. The new tensor data
will be allocated by default.

* **Parameters:**

  - type: :doc:`element <../enums/element>` | :doc:`elementTypeString <../types/elementTypeString>`

    The element type of the new tensor.

  - shape: number[]

    The shape of the new tensor.

* **Returns:** :doc:`Tensor <./Tensor>`

.. code-block:: ts

   new (
       type: element | elementTypeString,
       shape: number[],
       tensorData: SupportedTypedArray,
   ): Tensor;

It constructs a tensor using the element type and shape. The new tensor wraps
allocated host memory.

* **Parameters:**

   - type: :doc:`element <../enums/element>` | :doc:`elementTypeString <../types/elementTypeString>`

      The element type of the new tensor.

   - shape: number[]

      The shape of the new tensor.

  - tensorData: :doc:`SupportedTypedArray <../types/SupportedTypedArray>`

      A subclass of ``TypedArray`` that will be wrapped by a ``Tensor``.

* **Returns:** :doc:`Tensor <./Tensor>`

.. code-block:: ts

   new (tensorData: string[]): Tensor;

It constructs a tensor using the element type and shape. The strings from the
array are used to fill the new tensor.
Each element of a string tensor is a string of arbitrary length, including an
empty string.

* **Parameters:**

  - tensorData: string[]

* **Returns:** :doc:`Tensor <./Tensor>`


Properties
#####################


.. rubric:: data

*

   .. code-block:: ts

      data: SupportedTypedArray

   This property provides access to the tensor's data.

   Its getter returns a subclass of ``TypedArray`` that corresponds to the
   tensor element type, e.g. ``Float32Array`` corresponds to ``float32``. The
   content of the ``TypedArray`` subclass is a copy of the tensor's underlaying
   memory.

   Its setter fills the underlaying tensor memory by copying the binary data
   buffer from the ``TypedArray`` subclass. An exception will be thrown if the
   size or type of array does not match the tensor.

   -  **Defined in:**
      `addon.ts:501 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L501>`__


Methods
#####################


.. rubric:: getData

*

   .. code-block:: ts

      getData(): SupportedTypedArray;

   It gets tensor data.

   * **Returns:** :doc:`SupportedTypedArray <../types/SupportedTypedArray>`

     A subclass of ``TypedArray`` corresponding to the tensor
     element type, e.g. ``Float32Array`` corresponds to float32.
   * **Defined in:**
     `addon.ts:511 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L511>`__

.. rubric:: getElementType

*

   .. code-block:: ts

      getElementType(): element

   It gets the tensor element type.

   * **Returns:** :doc:`element <../enums/element>`

   * **Defined in:**
     `addon.ts:505 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L505>`__


.. rubric:: getShape

*

   .. code-block:: ts

      getShape(): number[]

   It gets the tensor shape.

   * **Returns:** number[]

   * **Defined in:**
     `addon.ts:515 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L515>`__


.. rubric:: getSize

*

   .. code-block:: ts

      getSize(): number

   It gets the tensor size as a total number of elements.

   * **Returns:** number

   * **Defined in:**
     `addon.ts:519 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L519>`__


.. rubric:: isContinuous

*

   .. code-block:: ts

      isContinuous(): boolean;

   Reports whether the tensor is continuous or not.

   * **Returns:** boolean

   * **Defined in:**
     `addon.ts:523 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L523>`__


.. rubric:: setShape

.. code-block:: ts

   setShape(shape: number[]): void;

Sets the shape of the tensor.

* **Parameters:**

   - shape: number[]

      Array of dimensions for the new shape.

* **Returns:** void

.. rubric:: copyTo

.. code-block:: ts

   copyTo(tensor: Tensor): void;

Copies data from this tensor to a destination tensor. The destination tensor
must have the same shape and element type.

* **Parameters:**

  - tensor: :doc:`Tensor <./Tensor>`

   The destination tensor to which the data will be copied.