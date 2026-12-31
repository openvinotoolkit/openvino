Interface PartialShape
======================

.. code-block:: ts

   interface PartialShape {
       new (shape?: string): PartialShape;
       getDimensions(): Dimension[];
       isDynamic(): boolean;
       isStatic(): boolean;
       toString(): string;
   }

* **Defined in:**
  `addon.ts:707 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L707>`__


.. _nodejs-partial-shape-constructor:

Constructors
#####################

.. rubric:: constructor

.. code-block:: ts

   new (shape?: string): PartialShape;

It constructs a ``PartialShape`` by passed string. Omit parameter to create
empty shape.

* **Parameters:**

  - shape: string, optional

   String representation of the shape.

* **Returns:** :doc:`PartialShape <./PartialShape>`


Methods
#####################


.. rubric:: getDimensions

*

  .. code-block:: ts

     getDimensions(): Dimension[]

  * **Returns:** :doc:`Dimension <../types/Dimension>`\[]

  * **Defined in:**
    `addon.ts:717 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L717>`__


.. rubric:: isDynamic

*

   .. code-block:: ts

      isDynamic(): boolean

   * **Returns:** boolean

   * **Defined in:**
     `addon.ts:715 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L715>`__


.. rubric:: isStatic

*

   .. code-block:: ts

      isStatic(): boolean

   * **Returns:** boolean

   * **Defined in:**
     `addon.ts:714 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L714>`__


.. rubric:: toString

*

   .. code-block:: ts

      toString(): string

   * **Returns:** string

   * **Defined in:**
     `addon.ts:716 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L716>`__
