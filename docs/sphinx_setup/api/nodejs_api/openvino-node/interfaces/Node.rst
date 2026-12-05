Interface Node
==============

A model operation returned by :doc:`Model.getOps <./Model>`.
Obtain nodes from a model rather than constructing an empty node.

.. code-block:: ts

   interface Node {
       new (): Node;
       getName(): string;
   }

Methods
#####################

.. rubric:: getName

.. code-block:: ts

   getName(): string;

Returns the unique name of the operation.

.. code-block:: ts

   for (const node of model.getOps()) {
     console.log(node.getName());
   }

* **TypeScript source:**
  `addon.ts:366 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L366>`__
