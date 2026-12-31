Interface PreProcessSteps
=========================


.. code-block:: ts

   interface PreProcessSteps {
       convertElementType(elementType?): PreProcessSteps;
       convertLayout(layout): PreProcessSteps;
       convertLayout(dims): PreProcessSteps;
       resize(algorithm): PreProcessSteps;
   }

* **Defined in:**
  `addon.ts:682 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L682>`__


Methods
#####################


.. rubric:: convertElementType

*

   .. code-block:: ts

      convertElementType(elementType?): PreProcessSteps

   It adds a step that converts the input tensor's element type.

   * **Parameters:**

     - ``Optional``

       elementType: :doc:`elementTypeString <../types/elementTypeString>` | :doc:`element <../enums/element>`

       The destination element type. If not specified, the element type of the model's input is used.

   * **Returns:** :doc:`PreProcessSteps <PreProcessSteps>`

   * **Defined in:**
     `addon.ts:690 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L690>`__


.. rubric:: convertLayout

*

   .. code-block:: ts

      convertLayout(layout): PreProcessSteps

   It adds a step that converts the input tensor's layout to the destination layout
   by inserting a transpose operation. The source layout is the one set with
   ``tensor().setLayout()``. If it is not set, no transpose is inserted.

   * **Parameters:**

     - layout: string

       The destination layout, for example ``"NCHW"``.

   * **Returns:** :doc:`PreProcessSteps <PreProcessSteps>`

   * **Defined in:**
     `addon.ts:698 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L698>`__

*

   .. code-block:: ts

      convertLayout(dims): PreProcessSteps

   It adds a step that transposes the input tensor's axes in the given order.

   * **Parameters:**

     - dims: number[]

       The new order of the axes, for example ``[0, 3, 1, 2]`` to go from NHWC to NCHW.
       It must contain each axis index from 0 to N-1 exactly once.

   * **Returns:** :doc:`PreProcessSteps <PreProcessSteps>`

   * **Defined in:**
     `addon.ts:705 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L705>`__


.. rubric:: resize

*

   .. code-block:: ts

      resize(algorithm): PreProcessSteps

   * **Parameters:**

     - algorithm: string| :doc:`resizeAlgorithm <../enums/resizeAlgorithm>`

   * **Returns:** :doc:`PreProcessSteps <PreProcessSteps>`

   * **Defined in:**
     `addon.ts:683 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L683>`__

