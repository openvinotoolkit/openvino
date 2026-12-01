Interface OutputTensorInfo
==========================

.. code-block:: ts

   interface OutputTensorInfo {
       setElementType(elementType: element | elementTypeString): InputTensorInfo;
       setLayout(layout: string): InputTensorInfo;
   }

Describes the application-visible output tensor's element type and layout.

* **Defined in:**
  `addon.ts:678 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L678>`__


Methods
#####################


.. rubric:: setElementType

*

   .. code-block:: ts

      setElementType(elementType: element | elementTypeString): InputTensorInfo

   * **Parameters:**

     - elementType: elementTypeString | element

   * **Returns:** :doc:`InputTensorInfo <./InputTensorInfo>`

   * **Defined in:**
     `addon.ts:679 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L679>`__

.. rubric:: setLayout

*

   .. code-block:: ts

      setLayout(layout: string): InputTensorInfo

   * **Parameters:**

     - layout: string

   * **Returns:** :doc:`InputTensorInfo <./InputTensorInfo>`

   * **Defined in:**
     `addon.ts:680 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L680>`__
