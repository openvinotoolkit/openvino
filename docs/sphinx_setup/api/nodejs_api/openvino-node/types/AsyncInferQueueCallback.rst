Type alias AsyncInferQueueCallback
==================================

A callback registered with
:doc:`AsyncInferQueue.setCallback <../interfaces/AsyncInferQueue>`.

.. code-block:: ts

   type AsyncInferQueueCallback = (
       error: null | Error,
       inferRequest: InferRequest,
       userData: object,
   ) => void;

* ``error``: an error that occurred during inference, or ``null`` if there is
  no error.
* ``inferRequest``: the completed :doc:`InferRequest <../interfaces/InferRequest>`
  from the pool. Read or copy its results within the callback because the queue
  reuses the request.
* ``userData``: the metadata object passed to ``startAsync()``.

* **Returns:** void

* **TypeScript source:**
  `addon.ts:728 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L728>`__
