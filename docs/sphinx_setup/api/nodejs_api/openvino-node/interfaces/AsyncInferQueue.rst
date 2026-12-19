Interface AsyncInferQueue
=========================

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

Creates ``AsyncInferQueue``.

* **Parameters:**

   - compiledModel: :doc:`CompiledModel <./CompiledModel>`

      The compiledModel that will be used to create ``InferRequest`` objects in
      the pool.

   - jobs: number, optional

      Number of ``InferRequest`` objects in the pool. Must be a non-negative
      integer. If not provided or set to ``0``, jobs number will be set
      automatically to the optimal number.

Methods
#####################

.. rubric:: setCallback

.. code-block:: ts

   setCallback(callback: AsyncInferQueueCallback): void;

Sets unified :doc:`callback <../types/AsyncInferQueueCallback>` on all
``InferRequest`` objects from the queue's pool. The callback that was previously
set will be replaced.

* **Parameters:**

   - callback: :doc:`AsyncInferQueueCallback <../types/AsyncInferQueueCallback>`

      Any function that matches callback's requirements.

.. rubric:: startAsync

.. code-block:: ts

   startAsync(
       inputData: { [inputName: string]: Tensor } | Tensor[],
       userData?: object,
   ): Promise<object>;

It starts asynchronous inference for the specified input data.

* **Parameters:**

   - inputData: Record<string, Tensor> | Tensor[]

      An object with the key-value pairs where the key is the input name and value
      is a tensor or an array with tensors.

   - userData: object, optional

      User data that will be passed to the callback.

* **Returns:** Promise<object>

   A promise that can be used to track callback completion.

.. rubric:: release

.. code-block:: ts

   release(): void;

Releases resources associated with this ``AsyncInferQueue`` instance. Call this
after all ``startAsync`` requests have completed and the queue is no longer needed.

* **TypeScript source:**
   `addon.ts:766 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L766>`__
