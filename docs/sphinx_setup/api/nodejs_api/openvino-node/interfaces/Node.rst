Interface Node
==============

.. code-block:: ts

   interface Node {
       new (): Node;
       getName(): string;
   }

Constructors
#####################

.. code-block:: ts

   new (): Node;

It constructs a default ``Node`` object.

Methods
#####################

.. rubric:: getName

.. code-block:: ts

   getName(): string;

It gets the unique name of the node.

* **Returns:** A string with the name of the node.

* **TypeScript source:**
  `addon.ts:366 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L366>`__
