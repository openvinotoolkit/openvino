Type alias AsyncInferQueueCallback
==================================

Callback function type for ``AsyncInferQueue`` operations.

.. code-block:: ts

   type AsyncInferQueueCallback = (
       error: null | Error,
       inferRequest: InferRequest,
       userData: object,
   ) => void;

* ``inferRequest``: the :doc:`InferRequest <../interfaces/InferRequest>` object
  from the queue's pool. It allows access to input and output tensors.
* ``userData``: user data passed to ``startAsync``. If data was not passed, it
  will be ``undefined``.
* ``error``: an optional error that occurred during inference, if any.

* **Returns:** void

* **TypeScript source:**
  `addon.ts:728 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L728>`__
