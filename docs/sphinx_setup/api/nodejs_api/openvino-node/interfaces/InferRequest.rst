InferRequest
============

.. code-block:: ts

   interface InferRequest {
       new (): InferRequest;
       getCompiledModel(): CompiledModel;
       getInputTensor(): Tensor;
       getInputTensor(idx: number): Tensor;
       getOutputTensor(): Tensor;
       getOutputTensor(idx?: number): Tensor;
       getTensor(nameOrOutput: string | Output): Tensor;
       infer(): {
           [outputName: string]: Tensor;
       };
       infer(inputData: { [inputName: string]: Tensor | SupportedTypedArray }): {
           [outputName: string]: Tensor;
       };
       infer(inputData: Tensor[] | SupportedTypedArray[]): {
           [outputName: string]: Tensor;
       };
       inferAsync(inputData: { [inputName: string]: Tensor } | Tensor[]): Promise<{
           [outputName: string]: Tensor;
       }>;
       setInputTensor(tensor: Tensor): void;
       setInputTensor(idx: number, tensor: Tensor): void;
       setOutputTensor(tensor: Tensor): void;
       setOutputTensor(idx: number, tensor: Tensor): void;
       setTensor(name: string, tensor: Tensor): void;
   }


The ``InferRequest`` object is used to make predictions and can be run in
asynchronous or synchronous manners.


* **Defined in:**
  `addon.ts:541 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L541>`__

Constructors
#####################

.. code-block:: ts

   new (): InferRequest;

It constructs a default ``InferRequest`` object. Use
:ref:`CompiledModel.createInferRequest <createInferRequest>` to get an
``InferRequest`` object specific for a given deployed model.


Methods
#####################


.. rubric:: getCompiledModel

*

   .. code-block:: ts

      getCompiledModel(): CompiledModel

   It gets the compiled model used by the InferRequest object.

   * **Returns:** :doc:`CompiledModel <CompiledModel>`

   * **Defined in:**
     `addon.ts:586 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L586>`__


.. rubric:: getInputTensor

*

   .. code-block:: ts

      getInputTensor(): Tensor

   It gets the input tensor for inference.

    * **Returns:**  :doc:`Tensor <Tensor>`

     The input tensor for the model. If the model has several inputs,
     an exception is thrown.

   * **Defined in:**
     `addon.ts:592 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L592>`__


   .. code-block:: ts

      getInputTensor(idx: number): Tensor

   It gets the input tensor for inference.

   * **Parameters:**

     - idx: number

       An index of the tensor to get.

   * **Returns:**  :doc:`Tensor <Tensor>`

     A tensor at the specified index. If the tensor with the specified
     idx is not found, an exception is thrown.

   * **Defined in:**
     `addon.ts:599 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L599>`__


.. rubric:: getOutputTensor

*

   .. code-block:: ts

      getOutputTensor(): Tensor

   It gets the output tensor for inference.

   * **Returns:**  :doc:`Tensor <Tensor>`

    The output tensor for the model. If the model has several outputs,
    an exception is thrown.

   * **Defined in:**
     `addon.ts:605 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L605>`__


   .. code-block:: ts

      getOutputTensor(idx?: number): Tensor

   It gets the output tensor for inference.

   * **Parameters:**

     - ``Optional``

       .. code-block:: ts

          idx: number

       An index of the tensor to get.

   * **Returns:**  :doc:`Tensor <Tensor>`

     A tensor at the specified index. If the tensor with the specified
     idx is not found, an exception is thrown.

   * **Defined in:**
     `addon.ts:612 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L612>`__

.. rubric:: getTensor

*

   .. code-block:: ts

      getTensor(nameOrOutput: string | Output): Tensor;

   It gets an input/output tensor for inference.
   If a tensor with the specified name or port is not found, an exception
   is thrown.

   * **Parameters:**

     - nameOrOutput: string | :doc:`Output <Output>`

       The name of the tensor or output object.

   * **Returns:**  :doc:`Tensor <Tensor>`

   * **Defined in:**
     `addon.ts:621 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L621>`__


.. rubric:: infer

*

   .. code-block:: ts

      infer(): { [outputName: string] : Tensor};

   It infers specified input(s) in the synchronous mode. Inputs have to be
   specified earlier using :ref:`InferRequest.setTensor <setTensor>` or
   :ref:`InferRequest.setInputTensor <setInputTensor>`

   * **Returns:**

     .. code-block:: ts

        {
        [outputName: string]: Tensor;
        }


   * **Defined in:**
     `addon.ts:554 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L554>`__


   .. code-block:: ts

      infer(inputData): {
          [outputName: string]: Tensor;
      }

   It infers specified input(s) in the synchronous mode.

   * **Parameters:**

     -

       .. code-block:: ts

          inputData: {
                     [inputName: string]: Tensor | SupportedTypedArray;
                     }

       An object with the key-value pairs where the key is the
       input name and value can be either a tensor or a ``TypedArray``. ``TypedArray``
       will be wrapped into ``Tensor`` underneath using the input shape and element type
       of the deployed model.

   * **Returns:**

     .. code-block:: ts

        {
        [outputName: string]: Tensor;
        }

   * **Defined in:**
     `addon.ts:562 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L562>`__


   .. code-block:: ts

      infer(inputData): {
          [outputName: string]: Tensor;
      }


   It infers specified input(s) in the synchronous mode.

   * **Parameters:**

     -

       .. code-block:: ts

          inputData: Tensor[] | SupportedTypedArray[]

       An array with tensors or ``TypedArrays``. ``TypedArrays`` will be
       wrapped into ``Tensors`` underneath using the input shape and element type
       of the deployed model. If the model has multiple inputs, the ``Tensors``
       and ``TypedArrays`` must be passed in the correct order.

   * **Returns:**

     .. code-block:: ts

        {
        [outputName: string]: Tensor;
        }

   * **Defined in:**
     `addon.ts:572 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L572>`__


.. rubric:: inferAsync

*

   .. code-block:: ts

      inferAsync(inputData): Promise<{
          [outputName: string]: Tensor;
      }>

   It infers specified input(s) in the asynchronous mode.

   * **Parameters:**

     -

       .. code-block:: ts

          inputData: Tensor[] | {
              [inputName: string]: Tensor;
          }

      Either an object mapping input names to tensors, or an array of tensors
      in model input order.

   * **Returns:**

     .. code-block:: ts

        Promise<{
         [outputName: string]: Tensor;
        }>


   * **Defined in:**
     `addon.ts:580 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L580>`__


.. rubric:: setInputTensor
   :name: setInputTensor

*

   .. code-block:: ts

      setInputTensor(tensor): void


   It sets the input tensor to infer models with a single input.

   * **Parameters:**

     - :doc:`Tensor <Tensor>`

       The input tensor. The element type and shape of the tensor must match
       the type and size of the model's input element. If the model has
       several inputs, an exception is thrown.

   * **Returns:**  void

   * **Defined in:**
     `addon.ts:628 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L628>`__


   .. code-block:: ts

      setInputTensor(idx, tensor): void

   It sets the input tensor to infer.

   * **Parameters:**

     - idx: number

       The input tensor index. If idx is greater than the number of
       model inputs, an exception is thrown.

     - :doc:`Tensor <Tensor>`

       The input tensor. The element type and shape of the tensor
       must match the input element type and size of the model.

   * **Returns:**  void

   * **Defined in:**
     `addon.ts:636 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L636>`__


.. rubric:: setOutputTensor

*

   .. code-block:: ts

      setOutputTensor(tensor): void

   It sets the output tensor to infer models with a single output.

   * **Parameters:**

     - :doc:`Tensor <Tensor>`

       The output tensor. The element type and shape of the tensor must match
       the output element type and size of the model. If the model has several
       outputs, an exception is thrown.

   * **Returns:**  void

   * **Defined in:**
     `addon.ts:643 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L643>`__


   .. code-block:: ts

      setOutputTensor(idx, tensor): void

   It sets the output tensor to infer.

   * **Parameters:**

     - idx: number

       The output tensor index.

     - :doc:`Tensor <Tensor>`

       The output tensor. The element type and shape of the tensor
       must match the output element type and size of the model.

   * **Returns:**  void

   * **Defined in:**
     `addon.ts:650 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L650>`__


.. rubric:: setTensor
   :name: setTensor

*

   .. code-block:: ts

      setTensor(name, tensor): void

   It sets the input/output tensor to infer.

   * **Parameters:**

     - name: string

       The input or output tensor name.

     - tensor: :doc:`Tensor <Tensor>`

       The tensor. The element type and shape of the tensor
       must match the input/output element type and size of the model.

   * **Returns:**  void

   * **Defined in:**
     `addon.ts:657 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L657>`__

