Interface AsyncInferQueue
=========================

Manages a pool of :doc:`InferRequest <./InferRequest>` objects for a
:doc:`CompiledModel <./CompiledModel>`. Submissions are queued when all requests
are busy.

.. code-block:: ts

   interface AsyncInferQueue {
       new (compiledModel: CompiledModel, jobs?: number): AsyncInferQueue;
       setCallback(callback: AsyncInferQueueCallback): void;
       startAsync(
           inputData: { [inputName: string]: Tensor } | Tensor[],
           userData?: object,
       ): Promise<object>;
       release(): void;
   }

Constructors
#####################

.. code-block:: ts

   new ov.AsyncInferQueue(compiledModel: CompiledModel, jobs?: number);

``compiledModel`` is the compiled model used to create requests.
``jobs`` specifies a positive number of requests in the pool. Omit it to select
the optimal number for the compiled model.

Methods
#####################

.. rubric:: setCallback

.. code-block:: ts

   setCallback(callback: AsyncInferQueueCallback): void;

Registers a :doc:`callback <../types/AsyncInferQueueCallback>` for all requests.
Call this before ``startAsync()``. Setting a new callback replaces the previous
one; do not change callbacks while requests are pending.

.. rubric:: startAsync

.. code-block:: ts

   startAsync(
       inputData: { [inputName: string]: Tensor } | Tensor[],
       userData?: object,
   ): Promise<object>;

Submits :doc:`Tensor <./Tensor>` objects, either keyed by input names or supplied
as an array in model input order. For dynamic inputs, set each tensor's shape
explicitly. Do not modify input data while its request is pending.

Pass an object as ``userData`` to associate metadata with the request.
It is passed to the callback. The returned promise can be used to track
callback completion.

* **Returns:** Promise<object>

.. rubric:: release

.. code-block:: ts

   release(): void;

Releases the queue's callback resources. Wait for **all** submitted promises to
settle before calling this method. It is safe to call it repeatedly. An active
callback can keep the Node.js event loop alive, so release the queue when it is
no longer needed.

* **TypeScript source:**
  `addon.ts:734 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L734>`__
