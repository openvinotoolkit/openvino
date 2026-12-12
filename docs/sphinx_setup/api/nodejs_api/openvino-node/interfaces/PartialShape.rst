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

Constructs a partial shape with ``new ov.PartialShape(...)``. Omit ``shape`` to
create an empty shape.

* **Parameters:**

  - shape: string, optional

    A string representation of the shape. For example, ``"[1,3,224,224]"`` is
    static, while ``"[?,3,1..224,1..224]"`` has a dynamic first dimension and
    bounded spatial dimensions.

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
