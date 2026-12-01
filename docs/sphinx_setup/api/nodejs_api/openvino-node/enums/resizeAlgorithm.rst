Enumeration resizeAlgorithm
===========================

The ``resizeAlgorithm`` enumeration selects the interpolation method for
:doc:`PreProcessSteps.resize <../interfaces/PreProcessSteps>`.
It is exposed as ``ov.resizeAlgorithm`` and ``ov.preprocess.resizeAlgorithm``.

.. code-block:: ts

   export declare enum resizeAlgorithm {
       RESIZE_NEAREST,
       RESIZE_CUBIC,
       RESIZE_LINEAR,
   }

.. rubric:: RESIZE_CUBIC

*

   .. code-block:: ts

      RESIZE_CUBIC: number

   -  **Defined in:**
      `addon.ts:785 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L785>`__


.. rubric:: RESIZE_LINEAR

*

   .. code-block:: ts

      RESIZE_LINEAR: number

   -  **Defined in:**
      `addon.ts:786 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L786>`__


.. rubric:: RESIZE_NEAREST

*

   .. code-block:: ts

      RESIZE_NEAREST: number

   -  **Defined in:**
      `addon.ts:784 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L784>`__
