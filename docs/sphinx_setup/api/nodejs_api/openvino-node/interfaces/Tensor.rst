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
inference. Create a tensor with ``new ov.Tensor(...)`` using one of the
:ref:`constructors <nodejs-tensor-constructors>` below.

* **Defined in:**
  `addon.ts:466 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L466>`__


.. _nodejs-tensor-constructors:

Constructors
#####################

.. rubric:: constructor

.. code-block:: ts

   new (type: element | elementTypeString, shape: number[]): Tensor;

Constructs a tensor with the specified element type and shape, allocating
storage for its data.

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

Constructs a tensor wrapping the supplied numeric typed array. ``type`` and
``shape`` have the same meaning as above.

* **Parameters:**

  - tensorData: :doc:`SupportedTypedArray <../types/SupportedTypedArray>`

    The array whose memory is shared with the tensor.

The caller is responsible for maintaining a reference to the array. Changes
to the original array are reflected in the tensor. Do not modify the array
during inference. This differs from the ``data`` getter and ``getData()``,
which return copies.

* **Returns:** :doc:`Tensor <./Tensor>`

.. code-block:: ts

   new (tensorData: string[]): Tensor;

Constructs a string tensor by copying the strings into tensor-owned storage.
Each string may have arbitrary length, including an empty string.

* **Parameters:**

  - tensorData: string[]

    The strings used to fill the tensor. Its shape is ``[tensorData.length]``.

* **Returns:** :doc:`Tensor <./Tensor>`


Properties
#####################


.. rubric:: data

*

   .. code-block:: ts

      data: SupportedTypedArray

   This property provides access to the tensor's data.

   Its getter returns a subclass of TypedArray that corresponds to the
   tensor element type, e.g. ``Float32Array`` corresponds to ``float32``. The
   content of the ``TypedArray`` subclass is a copy of the tensor's underlying
   memory. Modifying a returned array does not change the tensor.

   Its setter fills the underlying tensor memory by copying the binary data
   buffer from the ``TypedArray`` subclass. An exception will be thrown if the size
   or type of array does not match the tensor.

   .. code-block:: ts

      const tensor = new ov.Tensor(ov.element.f32, [2]);
      tensor.data = new Float32Array([1, 2]);
      console.log(tensor.data);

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
     Like the ``data`` getter, this method returns a copy.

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

Changes the tensor shape. ``shape`` is an array of dimensions for the new shape.

* **Returns:** void

.. rubric:: copyTo

.. code-block:: ts

   copyTo(tensor: Tensor): void;

Copies this tensor's data into the destination ``tensor``. Use a destination
with the same element type and shape. The copy does not share storage with the
source when the tensors have separate allocations.

* **Parameters:**

  - tensor: :doc:`Tensor <./Tensor>`

    The destination tensor.

* **Returns:** void

.. code-block:: ts

   const source = new ov.Tensor(ov.element.f32, [2, 2]);
   source.data = new Float32Array([1, 2, 3, 4]);
   source.setShape([4]);
   const destination = new ov.Tensor(ov.element.f32, [4]);
   source.copyTo(destination);
   console.log(destination.data);