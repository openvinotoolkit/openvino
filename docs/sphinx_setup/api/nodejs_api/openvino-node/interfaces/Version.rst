Interface Version
=================

Version information that describes the OpenVINO runtime or a device plugin.

The object also defines a non-enumerable ``toString()`` that returns a
formatted, multi-line representation (description, version and build number).
It does not appear in ``Object.keys()``, spread or ``JSON.stringify()``.

.. code-block:: ts

   interface Version {
       buildNumber: string;
       description: string;
   }

Properties
#####################

.. rubric:: buildNumber

.. rubric:: description

* **TypeScript source:**
  `addon.ts:36 <https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/js/node/lib/addon.ts#L36>`__
