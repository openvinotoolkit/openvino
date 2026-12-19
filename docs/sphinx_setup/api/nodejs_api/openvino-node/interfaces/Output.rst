Interface Output
================


.. code-block:: ts

   interface Output {
   new (): Output;
   anyName: string;
   shape: number[];
   getAnyName(): string;
   getPartialShape(): PartialShape;
   getShape(): number[];
   toString(): string;
   }

* **Defined in:**
  `addon.ts:662 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L662>`__

Constructors
#####################

.. code-block:: ts

   new (): Output;


Properties
#####################


.. rubric:: anyName


*

   .. code-block:: ts

      anyName: string

   -  **Defined in:**
      `addon.ts:664 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L664>`__



.. rubric:: shape

*

   .. code-block:: ts

      shape: number[]

   -  **Defined in:**
      `addon.ts:665 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L665>`__


Methods
#####################


.. rubric:: getAnyName

*

   .. code-block:: ts

     getAnyName(): string

   * **Returns:** string

   * **Defined in:**
     `addon.ts:667 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L667>`__

.. rubric:: getPartialShape

*

   .. code-block:: ts

       getPartialShape(): PartialShape

   * **Returns:** :doc:`PartialShape <PartialShape>`

   * **Defined in:**
     `addon.ts:669 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L669>`__

.. rubric:: getShape

*

   .. code-block:: ts

      getShape(): number[]

   * **Returns:** number[]

   * **Defined in:**
     `addon.ts:668 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L668>`__

.. rubric:: toString

*

   .. code-block:: ts

      toString(): string

   * **Returns:** string

   * **Defined in:**
     `addon.ts:666 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L666>`__

